"""The grandmother's kitchen: a white range of 1950, a refrigerator with round shoulders, cupboards she painted herself, and cookies for people who did not come. World axes of the plan, floor at 0.
The helpers up to `# --- Cupboards` are gbath.py's as well."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from drape import curtain, fall
from drape import sheet as cloth
from gplan import Y1
from gwalls import BRASS_C
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import SHEETS, framed, hang, material, where
from small import blob, cable, draped, flatly, ink, write
from things import at, dim, disc, level, puff, quad, star_points
from walls import on

WHITE: Tint = (0.57, 0.56, 0.52, 0)
"""Enamel, washed for forty-six years."""
JADE = srgb("#a8b192", "trim")
"""She has painted the cupboards three times, always the same."""
INSIDE: Tint = (0.50, 0.475, 0.40, 0)
CHROME: Tint = (0.55, 0.55, 0.54, 0)
IRON: Tint = (0.13, 0.125, 0.12, 0)
BLACK = srgb("#17171a", "plastic")
RED = srgb("#8c2620", "plastic")
TOP = srgb("#7c3e32", "plastic")
CHINA: Tint = (0.55, 0.535, 0.48, 0)
"""On `enamel`: cups and plates. `glaze` ends at a mid grey, however light its tint."""
GILT = srgb("#a8843c", "chrome")
WEST, FRONT = -2.95, 4.92
HIGH = 0.9
STOVE = -0.745
"""Middle of the range on the back wall."""
COLD, BAKE = -2.42, -1.485
"""Middles of the refrigerator and of the counter beside it, on the front wall."""
LEAF = 4.5255
"""Face of the cellar door, on which her apron hangs."""
WEAVE = {"curtain": 6.0, "cloth_plain": 4.0, "wool": 2.0, "wallpaper_small": 2.6}
"""How much finer cloth is woven than the palette has it."""
STEAM: list[list[float]] = []
"""Where the kettle steams."""


def woven(p: Mesh, first: int) -> None:
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


# --- Shapes that the hand knows
def mark(p: Mesh) -> tuple[int, int, int]:
    """Where the mesh stands now: for `age`, which changes what is added after it."""
    return len(p.faces), len(p.verts), p.count


def age(p: Mesh, start: tuple[int, int, int], fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> None:
    """Wear and yellowing. fn(x, y, z), in the frame that is current now, says for each corner what its tint is multiplied by: (n,) or (n, 3)."""
    m = np.linalg.inv(p.frames[-1])
    k = np.asarray(fn(*(np.vstack(p.verts[start[1] :]) @ m[:3, :3].T + m[:3, 3]).T), float)
    k = np.repeat(k[:, None], 3, 1) if k.ndim == 1 else k
    for i in range(start[0], len(p.faces)):
        t = np.array(p.tints[i], float)
        t[:, :3] = np.clip(t[:, :3] * k[np.asarray(p.faces[i]) - start[2]], 0, 1)
        p.tints[i] = t


def loops(p: Mesh, rings: Sequence[np.ndarray], mat: str, tint: Tint | Sequence[Tint] = PLAIN, smooth: bool = True, cap: bool = False, first: bool = False) -> None:
    """A skin over rings of equally many corners, each counterclockwise as seen from where the last one lies. tint: one, or one for each ring. cap closes the last one, first the first, both flat."""
    n = len(rings[0])
    many = np.ndim(tint) == 2
    t = np.repeat(np.asarray(tint, float), n, 0) if many else tint
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 1) for i in range(n)]
    p.add(np.vstack(rings), f, mat, t, smooth=smooth)
    if cap:
        p.poly(rings[-1], mat, tint[-1] if many else tint)
    if first:
        p.poly(rings[0][::-1], mat, tint[0] if many else tint)


def turned(p: Mesh, prof: Sequence[tuple[float, float]], mat: str, sides: int = 16, at: Sequence[float] = (0, 0, 0), tint: Tint = PLAIN) -> None:
    """Mesh.lathe, but where the outline ends on the axis (radius under a millimetre) it closes in a fan and not in quads that have lost a side: half the triangles there.
    Nothing small gets more sides than an eye can count from half a metre."""
    q = np.asarray(prof, float)
    sides = min(sides, int(np.interp(q[:, 0].max(), (0.006, 0.012, 0.02, 0.035, 0.05, 0.08, 0.12), (5, 6, 8, 11, 14, 18, 24))))
    tip = [q[0, 0] < 1e-3, q[-1, 0] < 1e-3]
    t = np.arange(sides + 1) / sides * 2 * math.pi
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    wide = max(float(q[:, 0].max()), 1e-4)
    v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(sides + 1, z)] for r, z in q]) + np.asarray(at, float)
    uv = np.vstack([np.c_[t * wide, np.full(sides + 1, u)] for u in run])
    n, last, f = sides + 1, len(q) - 2, []
    for j in range(len(q) - 1):
        for i in range(sides):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            f.append((a, c, d) if j == 0 and tip[0] else (a, b, d) if j == last and tip[1] else (a, b, c, d))
    p.add(v, f, mat, tint, uv, smooth=True)


def rod(p: Mesh, points: Sequence[Sequence[float]], radius: float | Sequence[float], mat: str, sides: int = 8, tint: Tint = PLAIN, caps: bool = True) -> None:
    """Mesh.tube with no more sides than its thickness deserves."""
    p.tube(points, radius, mat, min(sides, int(np.interp(np.max(radius), (0.0035, 0.0045, 0.0075, 0.012, 0.02), (3, 4, 5, 7, 10)))), tint, caps)


def oblong(x0: float, y0: float, x1: float, y1: float, r: float | Sequence[float], n: int | Sequence[int] = 3) -> np.ndarray:
    """A rectangle with round corners, counterclockwise from its lower right one, 4 (n + 1) corners. r and n: one, or for lower right, upper right, upper left, lower left."""
    ns = [n] * 4 if isinstance(n, int) else list(n)
    rs = [r] * 4 if np.ndim(r) == 0 else list(r)
    out = []
    for k, (cx, cy, sx, sy) in enumerate(((x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1), (x0, y0, 1, 1))):
        for t in np.linspace(-math.pi / 2, 0, ns[k] + 1) + k * math.pi / 2:
            out.append((cx + rs[k] * (sx + math.cos(t)), cy + rs[k] * (sy + math.sin(t))))
    return np.array(out)


def flatwise(ring: np.ndarray, z: float) -> np.ndarray:
    """A ring laid level at z."""
    return np.c_[ring, np.full(len(ring), z)]


def upright(ring: np.ndarray, y: float) -> np.ndarray:
    """A ring stood up at y, to be seen from -y."""
    return np.c_[ring[:, 0], np.full(len(ring), y), ring[:, 1]]


def bend(points: Sequence[Sequence[float]], fine: int = 4) -> np.ndarray:
    """An easy curve through the points (Catmull and Rom)."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)


def pillow(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, thick: float, r: float | Sequence[float], roll: float, bulge: float, mat: str, tint: Tint, n: int | Sequence[int] = 3) -> Callable[[float, float], float]:
    """A door pressed from sheet metal: stands on a front at y, its edges rolled over, its face swelling by `bulge`. Gives fn(x, z), the y of its face there, for what is screwed or stuck to it."""
    rs = [r] * 4 if np.ndim(r) == 0 else list(r)
    out = lambda g, yy: upright(oblong(x0 + g, z0 + g, x1 - g, z1 - g, [max(q - g, 0.0015) for q in rs], n), yy)
    cx, cz, f = (x0 + x1) / 2, (z0 + z1) / 2, y - thick
    arc = np.linspace(0, math.pi / 2, 5 if roll > 0.025 else 3)  # as many as its own roundness asks for
    rings = [out(0, y), *(out(roll * (1 - math.cos(q)), f + roll * (1 - math.sin(q))) for q in arc)]
    edge = oblong(x0 + roll, z0 + roll, x1 - roll, z1 - roll, [max(q - roll, 0.0015) for q in rs], n) - (cx, cz)
    for s in (0.82, 0.45) if bulge else ():
        rings.append(upright(edge * s + (cx, cz), f - bulge * (1 - s * s)))
    loops(p, rings, mat, tint, cap=True)
    hx, hz = (x1 - x0) / 2 - roll, (z1 - z0) / 2 - roll
    return lambda x, z: f - bulge * (1 - min(1.0, max(abs(x - cx) / hx, abs(z - cz) / hz)) ** 2)


def soft(p: Mesh, lo: Sequence[float], hi: Sequence[float], r: float, mat: str, tint: Tint = PLAIN, n: int = 1, foot: bool = False) -> None:
    """A box with every edge rolled, standing on its z: four corners round by r, its upper edge by r, open below unless foot."""
    (a, b, c), (d, e, f) = lo, hi
    r = min(r, (d - a) * 0.49, (e - b) * 0.49, (f - c) * 0.95)
    o = lambda g, z: flatwise(oblong(a + g, b + g, d - g, e - g, max(r - g, 0.0004), n), z)
    loops(p, [o(0, c), o(0, f - r), o(r * 0.29, f - r * 0.29), o(r, f)], mat, tint, cap=True, first=foot)


def sweep(p: Mesh, path: Sequence[Sequence[float]], prof: Sequence[tuple[float, float]], mat: str, tint: Tint = PLAIN, shut: bool = False) -> None:
    """A moulding laid level along path, mitred at its corners. prof: (out, z) from its inner upper edge outward and down; out is to the right of the way."""
    q, o = np.asarray(path, float), np.asarray(prof, float)
    n = len(q)
    d = np.array([q[(i + 1) % n] - q[i] for i in range(n)])
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    right = np.c_[d[:, 1], -d[:, 0]]
    turn = [(right[i - 1] + right[i]) / (1 + right[i - 1] @ right[i]) if shut or 0 < i < n - 1 else right[max(0, min(i, n - 1) - (i == n - 1))] for i in range(n)]
    k = len(o)
    for i in range(n if shut else n - 1):
        j = (i + 1) % n
        v = np.array([(*(q[s] + turn[s] * out), z) for s in (i, j) for out, z in o])
        p.add(v, [(m, m + 1, k + m + 1, k + m) for m in range(k - 1)], mat, tint, smooth=True)


def handle(p: Mesh, x0: float, x1: float, z: float, y: float, off: float = 0.04, r: float = 0.0085, sides: int = 6) -> None:
    """A chrome bar across a door whose face is at y, standing off it on two feet."""
    e = min(0.022, (x1 - x0) * 0.2)
    rod(p, [(x0, y + 0.004, z), (x0 + 0.002, y - off * 0.6, z), (x0 + e * 0.5, y - off * 0.93, z), (x0 + e * 1.4, y - off, z), (x1 - e * 1.4, y - off, z), (x1 - e * 0.5, y - off * 0.93, z), (x1 - 0.002, y - off * 0.6, z), (x1, y + 0.004, z)],
           [r * 1.35, r * 1.1, r, r, r, r, r * 1.1, r * 1.35], "chrome", sides, CHROME, caps=False)


def dyed(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, hue: Callable[[int, int], Tint], thick: float) -> None:
    """drape.patched without a back: for cloth that hangs before something."""
    draped(p, x, rest, mat, hue, edge=hue(0, 0), thick=thick)


def hung(p: Mesh, half: Sequence[tuple[float, float]], long: float, mat: str, tint: Tint, *, full: float = 1.25, nu: int = 13, nv: int = 14, deep: float = 0.06, off: float = 0.02, held: float = 0.02, seed: int = 0, stiff: float = 0.12,
         thick: float = 0.004, hue: Callable[[int, int], Tint] | None = None, back: bool = False, folds: float = 2.5) -> np.ndarray:
    """Cloth let go from a hook against a wall at y 0, its top at z 0. half: (how far up, 0 to 1; half its width there); full: how much more cloth there is than that; held: the upper part, in metres, that does not fall."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    w = np.interp(v, *np.array(sorted(half)).T)
    a = u * 2 - 1
    q = np.stack([a * w, -(off + deep * np.sqrt(np.clip(1 - a**2, 0, 1)) * np.interp(v, (0, 0.8, 1), (1, 1, 0.5))) - 0.016 * np.sin(u * folds * 2 * math.pi + seed) * (1.1 - v), -long * (1 - v)], -1)
    rest = np.stack([a * w * full, v * long], -1)
    x = fall(q, rest, v > 1 - held / long, wall=-0.002, seconds=1.4, stiff=stiff, rounds=12, seed=seed)
    if hue:
        dyed(p, x, rest, mat, hue, thick)
    else:
        cloth(p, x, rest, mat, tint, thick, back)
    return x


def over_rail(p: Mesh, wide: float, front: float, rear: float, r: float, mat: str, hue: Callable[[int, int], Tint], nu: int = 7, nv: int = 15, seed: int = 0, askew: float = 0.0, thick: float = 0.005, full: float = 1.04, wall: float | None = None) -> np.ndarray:
    """A towel over a bar along x at the origin, bar of radius r: hangs `front` metres down before it, `rear` behind. hue(i, j) counts from its rear hem. askew: its front hem hangs lower on the left. Gives where it hangs."""
    arc = math.pi * (r + thick)
    behind = max(1, round((nv - 2) * rear / (rear + front)))
    s = np.r_[np.linspace(-rear, -arc / 2, behind + 1), 0, np.linspace(arc / 2, front, nv - 1 - behind)]
    u = np.linspace(0, 1, nu + 1)
    ang = np.clip(s / arc + 0.5, 0, 1) * math.pi
    y, z = (r + thick) * np.cos(ang), (r + thick) * np.sin(ang)
    z = z - np.where(s > arc / 2, s - arc / 2, 0) - np.where(s < -arc / 2, -s - arc / 2, 0)
    q = np.array([[((0.5 - a) * wide + 0.004 * math.sin(k * 0.9 + seed), y[k] - (0.006 * math.sin(a * 9 + seed) * (0.3 + abs(s[k]) * 2) if s[k] > 0 else 0), z[k] + askew * (0.5 - a) * np.sign(s[k])) for a in u] for k in range(nv + 1)])
    rest = np.stack(np.meshgrid(u * wide * full, s), -1)
    pins = np.abs(np.broadcast_to(s[:, None], (nv + 1, nu + 1))) < arc * 0.62
    x = fall(q, rest, pins, seconds=1.0, stiff=0.2, rounds=10, seed=seed, wall=wall)
    dyed(p, x, rest, mat, hue, thick)
    return x


def clock_face(p: Mesh, r: float, hour: float, minute: float, rim: tuple[str, Tint] = ("chrome", (0.5, 0.48, 0.44, 0)), dial: str = "#cfc8b2", deep: float = 0.007, n: int = 18) -> None:
    """Upright, its middle at the origin: a rolled ring, a dial with strokes for the hours, hands."""
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda k, y: np.c_[r * k * np.cos(t), np.full(n, y), r * k * np.sin(t)]
    loops(p, [ring(1.12, 0), ring(1.12, -deep * 0.6), ring(1.08, -deep), ring(1.02, -deep), ring(0.98, -deep * 0.35)], *rim)
    p.poly(ring(0.98, -deep * 0.35), "trim", srgb(dial, "trim"))
    y = -deep * 0.35 - 0.0006
    for i in range(12):
        q = i * math.pi / 6
        c, s, w = math.cos(q), math.sin(q), r * (0.022 if i % 3 else 0.045)
        p.poly([(a * s + b * c, y, a * c - b * s) for a, b in ((r * 0.8, -w), (r * 0.8, w), (r * 0.92, w), (r * 0.92, -w))], "plastic", BLACK)
    for k, (turn, long, w) in enumerate(((hour / 12 + minute / 720, 0.5, 0.05), (minute / 60, 0.76, 0.034))):
        q = turn * 2 * math.pi
        c, s = math.cos(q), math.sin(q)
        p.poly([(r * (a * s + b * c), y - 0.001 - 0.001 * k, r * (a * c - b * s)) for a, b in ((-0.14, -w), (-0.14, w), (long, w * 0.4), (long, -w * 0.4))], "plastic", BLACK)
    with at(p, (0, y - 0.0021, 0), pitch=90):
        turned(p, [(r * 0.07, 0), (0.0003, 0.0015)], "chrome", 6)


# --- Cupboards
def knob(p: Mesh, x: float, y: float, z: float) -> None:
    """White china on a chrome foot."""
    with at(p, (x, y, z), pitch=90):
        turned(p, [(0.011, 0), (0.0075, 0.01)], "chrome", 6, tint=CHROME)
        turned(p, [(0.009, 0.009), (0.0165, 0.016), (0.0155, 0.024), (0.0004, 0.028)], "enamel", 8, tint=CHINA)


def door(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, side: int = 1, bars: tuple[int, int] | None = None, ajar: float = 0.0, tint: Tint = JADE, pull: float | None = None) -> None:
    """A lipped cupboard door on a front at y: a frame with rolled edges round a panel let in, or with bars where the glass is. side: where its knob sits. ajar: degrees it stands open. Glass itself cannot be drawn."""
    hinge, t, m = (x0 if side > 0 else x1), 0.02, 0.048
    with at(p, (hinge, y, 0), -ajar * side):
        x0, x1 = x0 - hinge, x1 - hinge
        first = mark(p)
        ring = lambda g, yy, r=0.007: upright(oblong(x0 + g, z0 + g, x1 - g, z1 - g, r, 1), yy)
        loops(p, [ring(0, 0), ring(0, -t + 0.005), ring(0.006, -t)], "trim", tint)
        loops(p, [ring(0.006, -t), ring(m, -t, 0.003)], "trim", tint, smooth=False)
        a, b, c, d = x0 + m, x1 - m, z0 + m, z1 - m
        if bars:
            loops(p, [ring(m, -t, 0.003), ring(m + 0.006, -t + 0.004, 0.003), ring(m + 0.006, 0, 0.003)], "trim", dim(tint, 0.92), smooth=False)
            for i in range(1, bars[0]):
                g = a + (b - a) * i / bars[0]
                p.box((g - 0.008, -t + 0.002, c), (g + 0.008, -0.002, d), "trim", tint, skip="bt")
            for j in range(1, bars[1]):
                g = c + (d - c) * j / bars[1]
                p.box((a, -t + 0.0026, g - 0.008), (b, -0.0014, g + 0.008), "trim", tint, skip="lr")
            if ajar:  # the back of its frame
                for q in ((x0, z0, a, z1), (b, z0, x1, z1), (a, z0, b, c), (a, d, b, z1)):
                    p.poly([(q[0], 0, q[1]), (q[0], 0, q[3]), (q[2], 0, q[3]), (q[2], 0, q[1])], "trim", dim(tint, 0.9))
        else:
            loops(p, [ring(m, -t, 0.003), ring(m + 0.008, -t + 0.0075, 0.003)], "trim", dim(tint, 0.84), smooth=False)
            p.poly(ring(m + 0.008, -t + 0.0075, 0.003), "trim", dim(tint, 0.96))
        kx, kz = (x1 - 0.024 if side > 0 else x0 + 0.024), pull if pull is not None else (z0 + 0.09 if z0 > 1 else z1 - 0.09)
        age(p, first, lambda x, y_, z: 1 - np.outer(0.1 * np.exp(-((x - kx) ** 2 + (z - kz) ** 2) / 0.006) + 0.05 * np.clip(0.2 - z, 0, 0.12) / 0.12, (0.7, 1, 1.5)))
        knob(p, kx, -t, kz)
    s = -0.004 * side
    for z in (z0 + 0.055, z1 - 0.09):  # butterfly hinges, painted over once and scraped clean again
        rod(p, [(hinge + s, y - t * 0.7, z), (hinge + s, y - t * 0.7, z + 0.034)], 0.0045, "chrome", 5, dim(CHROME, 0.9), caps=False)


def drawer(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, out: float = 0.0) -> None:
    """Its front, rolled at the edges, with a cup of chrome one's fingers go under. out: how far somebody has left it open."""
    y -= out
    pillow(p, x0, z0, x1, z1, y, 0.02, 0.007, 0.006, 0.0, "trim", JADE, 1)
    if out:
        p.box((x0 + 0.02, y, z0 + 0.015), (x1 - 0.02, y + out, z1 - 0.02), "trim", dim(INSIDE, 0.7), skip="fkt")
    with at(p, ((x0 + x1) / 2, y - 0.02, (z0 + z1) / 2 + 0.008)):
        t = np.linspace(0, math.pi, 7)
        rings = [np.c_[0.042 * k * np.cos(t), np.full(7, yy), -0.004 + 0.024 * k * np.sin(t)] for k, yy in ((1.0, 0.0), (0.93, -0.014), (0.55, -0.022), (0.05, -0.0235))]
        p.add(np.vstack(rings), [(7 * j + i, 7 * j + i + 1, 7 * j + 8 + i, 7 * j + 7 + i) for j in range(3) for i in range(6)], "chrome", CHROME, smooth=True)


def carcase(p: Mesh, x0: float, x1: float, deep: float, ends: str = "lr", toe: float = 0.09, top: float = HIGH - 0.035) -> float:
    """What the lower doors hang on: a front with a dark line where the doors meet it, a foot set back, sides. Gives the y of its front."""
    f = -deep + 0.045
    quad(p, x0, toe, x1, top, "trim", dim(JADE, 0.86), f)
    quad(p, x0, 0, x1, toe, "paint", (0.06, 0.055, 0.045, 0), f + 0.06)
    p.poly([(x0, f, toe), (x0, f + 0.06, toe), (x1, f + 0.06, toe), (x1, f, toe)], "trim", dim(JADE, 0.3))
    for x, s, k in ((x0, 1, "l"), (x1, -1, "r")):
        if k in ends:
            p.poly([(x, 0, 0), (x, f + 0.06, 0), (x, f + 0.06, toe), (x, f, toe), (x, f, top), (x, 0, top)][::s], "trim", dim(JADE, 0.96))
    return f


def counter(p: Mesh, x0: float, x1: float, deep: float, back: float = 0.0, ends: tuple[bool, bool] = (True, True), hole: tuple[float, float, float, float] | None = None, worn: Sequence[tuple[float, float, float]] = ()) -> None:
    """Linoleum, brick red once, let into a band of steel; pale where she stands and kneads. hole: x0, y0, x1, y1 for a sink."""
    xs = np.unique(np.r_[np.linspace(x0, x1, max(2, round((x1 - x0) / 0.12)) + 1), (hole[0], hole[2]) if hole else ()])
    ys = np.unique(np.r_[np.linspace(-deep, -back, max(2, round((deep - back) / 0.12)) + 1), (hole[1], hole[3]) if hole else ()])
    x, y = (q.ravel() for q in np.meshgrid(xs, ys))
    k = 1 + 0.04 * np.sin(x * 21 + 2 * np.sin(y * 17)) - 0.12 * np.exp(-(((y + back) / 0.05) ** 2))
    for cx, cy, r in worn:
        k = k + 0.3 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r**2)
    n = len(xs)
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(ys) - 1) for i in range(n - 1)
         if not hole or not (hole[0] < (xs[i] + xs[i + 1]) / 2 < hole[2] and hole[1] < (ys[j] + ys[j + 1]) / 2 < hole[3])]
    p.add(np.c_[x, y, np.full(len(x), HIGH)], f, "plastic", np.c_[np.outer(k, TOP[:3]) * [1, 1.02, 1.03], np.zeros(len(x))])
    h = HIGH
    band = [(-0.007, h + 0.0003), (-0.005, h + 0.0018), (0.0, h + 0.0014), (0.003, h - 0.0016), (0.0034, h - 0.009), (0.0014, h - 0.0115), (0.0014, h - 0.0215), (0.0034, h - 0.024), (0.0034, h - 0.032), (0.001, h - 0.0365), (-0.03, h - 0.037)]
    way = [(x0, -back)] * ends[0] + [(x0, -deep), (x1, -deep)] + [(x1, -back)] * ends[1]
    sweep(p, way, band, "chrome", (0.42, 0.42, 0.41, 0))


# --- China, tins, what stands on shelves
def plate(p: Mesh, r: float = 0.12, rim: Tint | None = None, sides: int = 20, tint: Tint = CHINA, under: bool = True) -> None:
    """under: whether one can see its foot."""
    if under:
        turned(p, [(r * 0.6, 0), (r * 0.98, 0.0145), (r * 0.98, 0.0185)], "enamel", sides, tint=tint)
    turned(p, [(r * 0.98, 0.0185), (r * 0.86, 0.0145)], "glaze" if rim else "enamel", sides, tint=rim or tint)
    turned(p, [(r * 0.86, 0.0145), (r * 0.62, 0.0065)], "enamel", sides, tint=tint)
    disc(p, (0, 0, 0.0065), r * 0.62, "enamel", tint, sides)


def cup(p: Mesh, r: float = 0.042, h: float = 0.062, tint: Tint = CHINA, line: Tint | None = None, sides: int = 15, full: Tint | None = None, over: bool = False, plain: bool = False) -> None:
    """A teacup, wider above. plain: for behind glass. over: turned upside down to dry, so that nobody sees into it."""
    prof = [(r * 0.5, 0), (r * 0.52, 0.004), (r * 0.72, h * 0.22), (r * 0.9, h * 0.55), (r, h * 0.97), (r * 0.985, h)]
    if plain:
        turned(p, [(r * 0.5, 0), (r * 0.76, h * 0.26), (r * 0.95, h * 0.72)], "enamel", 8, tint=tint)
        turned(p, [(r * 0.95, h * 0.72), (r, h)], "glaze" if line else "enamel", 8, tint=line or tint)
        turned(p, [(r, h), (0.0005, h * 0.2)], "enamel", 8, tint=dim(tint, 0.82))
        rod(p, [(r * 0.93, 0, h * 0.86), (r * 1.5, 0, h * 0.82), (r * 1.4, 0, h * 0.4), (r * 0.8, 0, h * 0.28)], 0.003, "enamel", 3, tint, caps=False)
        return
    with at(p, (0, 0, h if over else 0), scale=(1, 1, -1) if over else 1):
        turned(p, prof, "enamel", sides, tint=tint)
        if line:
            turned(p, [(r * 0.965 + 0.0009, h * 0.8), (r * 0.99 + 0.0009, h * 0.9)], "glaze", sides, tint=line)
        if over:
            disc(p, (0, 0, 0.0005), r * 0.5, "enamel", tint, sides)
            p.faces[-1], p.uvs[-1], p.tints[-1] = p.faces[-1][::-1], p.uvs[-1][::-1], p.tints[-1][::-1]
        else:
            turned(p, [(r * 0.985, h), (r * 0.93, h * 0.97), (r * 0.8, h * 0.5), (r * 0.5, h * 0.12), (0.0005, h * 0.1)], "enamel", sides, tint=dim(tint, 0.92))
            if full:
                disc(p, (0, 0, h * 0.72), r * 0.865, "glaze", full, sides)
        rod(p, bend([(r * 0.93, 0, h * 0.86), (r * 1.4, 0, h * 0.9), (r * 1.55, 0, h * 0.6), (r * 1.2, 0, h * 0.3), (r * 0.74, 0, h * 0.26)], 2), 0.0032, "enamel", 4, tint, caps=False)


def saucer(p: Mesh, r: float = 0.07, line: Tint | None = None, sides: int = 18) -> None:
    plate(p, r, line, sides)


def bowl(p: Mesh, r: float, h: float, tint: Tint, sides: int = 14, inside: Tint | None = None, mat: str = "glaze") -> None:
    turned(p, [(r * 0.5, 0), (r * 0.8, h * 0.4), (r * 0.96, h * 0.86), (r * 1.02, h * 0.9), (r * 0.98, h)], mat, sides, tint=tint)
    turned(p, [(r * 0.98, h), (r * 0.72, h * 0.36)], "enamel" if inside else mat, sides, tint=inside or dim(tint, 0.9))
    disc(p, (0, 0, h * 0.36), r * 0.72, "enamel" if inside else mat, dim(inside or tint, 0.85), sides)


def tumbler(p: Mesh, r: float, h: float, tint: Tint, sides: int = 9, over: bool = True) -> None:
    """Pressed glass; clear is not to be had, so it is coloured."""
    if over and p.clear([(r, 0.0), (r * 0.78, h - 0.001), (r * 0.7, h), (0.0005, h), (0.0005, h - 0.008), (r * 0.72, h - 0.009), (r * 0.94, 0.0)], 14):
        return
    if over:
        turned(p, [(r, 0), (r * 0.78, h)], "glaze", sides, tint=tint)
        disc(p, (0, 0, h), r * 0.78, "glaze", tint, sides)
    else:
        turned(p, [(r * 0.78, 0), (r * 0.8, 0.004), (r, h - 0.002), (r * 0.94, h - 0.002), (r * 0.74, 0.02), (0.0005, 0.018)], "glaze", sides, tint=tint)


def round_print(p: Mesh, name: str, r: float, z: float, n: int = 18, sheet: str = "prints") -> None:
    """A round cut out of one of the pictures of tools/kit/prints.py, lying at z."""
    c = SHEETS[sheet][name]
    t = np.arange(n) / n * 2 * math.pi
    u0, v0, u1, v1 = where(sheet, name, c.aspect, 1.0)
    k = 0.47 if c.aspect != 1 else 0.5
    ru, rv = (k / c.aspect, k) if c.aspect > 1 else (k, k * c.aspect)
    uv = np.c_[u0 + (u1 - u0) * (0.5 + ru * np.cos(t)), v0 + (v1 - v0) * (0.5 + rv * np.sin(t))]
    p.add(np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)], [range(n)], material(sheet, name), PLAIN, uv)


def tin(p: Mesh, r: float, h: float, dye: str, lid: str = "", band: str = "#a8843c", open_: bool = False, sides: int = 24) -> None:
    """A cookie tin of painted sheet iron. lid: the picture on it; open_: without its lid."""
    t, g = srgb(dye, "paint"), srgb(band, "paint")
    turned(p, [(r * 0.97, 0), (r, 0.003), (r, h * 0.2)], "paint", sides, tint=t)
    turned(p, [(r + 0.0009, h * 0.2), (r + 0.0009, h * 0.27)], "paint", sides, tint=g)
    turned(p, [(r, h * 0.27), (r, h - (0.004 if open_ else 0.02))], "paint", sides, tint=t)
    if open_:
        turned(p, [(r, h - 0.004), (r + 0.0018, h - 0.002), (r, h), (r - 0.002, h - 0.002), (r - 0.002, 0.004), (0.0005, 0.003)], "chrome", sides, tint=(0.4, 0.37, 0.3, 0))
    else:
        cover(p, r, h - 0.02, dye, lid, band, sides)


def cover(p: Mesh, r: float, z: float, dye: str, lid: str, band: str = "#a8843c", sides: int = 24) -> None:
    """A tin's lid, its lower edge at z."""
    turned(p, [(r + 0.0005, z), (r + 0.0025, z + 0.001), (r + 0.0025, z + 0.016), (r - 0.001, z + 0.02), (r * 0.92, z + 0.0185)], "paint", sides, tint=srgb(band, "paint"))
    if lid:
        round_print(p, lid, r * 0.925, z + 0.0186, sides, "wares" if lid == "cookie_tin" else "prints")
    else:
        disc(p, (0, 0, z + 0.0186), r * 0.925, "paint", srgb(dye, "paint"), sides)


def frill(p: Mesh, r: float, z0: float, z1: float, tint: Tint, seed: int = 0, n: int = 26) -> None:
    """Waxed paper that lines a tin and stands over its edge, creased, in a wave of its own."""
    t = np.arange(n) / n * 2 * math.pi
    rng = np.random.default_rng(seed)
    k = np.where(np.arange(n) % 2, 0.97, 0.925) + rng.normal(0, 0.008, n)
    lean = 1.02 + 0.10 * (0.5 + 0.5 * np.sin(t * 3 + seed)) + rng.normal(0, 0.012, n)
    rise = 0.010 * np.sin(t * 2 + seed * 1.7) + rng.normal(0, 0.0022, n)
    v = np.vstack([np.c_[r * q * np.cos(t), r * q * np.sin(t), z] for q, z in ((k, np.full(n, z0)), (k, np.full(n, z1 - 0.018)), (k * lean, z1 + rise))])
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(2) for i in range(n)]
    p.add(v, f[n:], "paper", tint)
    p.add(v * (0.985, 0.985, 1), [q[::-1] for q in f], "paper", dim(tint, 0.95))


DOUGH, BAKED = srgb("#c2935a", "linoleum"), srgb("#8a5628", "linoleum")


def cookie(p: Mesh, kind: int, seed: int, r: float = 0.028) -> None:
    """0 a star with sugar icing, 1 a round one with jam, 2 a half moon in sugar, 3 a tree in green, 4 a molasses round. Brown underneath and at the edge."""
    rng = np.random.default_rng(seed)
    tone = float(rng.uniform(0.86, 1.12))
    if kind == 0:
        o = np.array(star_points(r * 1.15, 5, 0.56, 0.3))
    elif kind == 2:
        a = np.linspace(-1.9, 1.9, 6)
        o = np.vstack([np.c_[r * np.cos(a), r * np.sin(a)], np.c_[r * 0.62 * np.cos(a[4:0:-1]) - 0.004, r * 0.62 * np.sin(a[4:0:-1])]]) - (r * 0.3, 0)
    elif kind == 3:
        o = np.array([(-0.2, -1), (0.2, -1), (0.2, -0.7), (0.85, -0.7), (0.4, -0.1), (0.62, -0.1), (0, 1.1), (-0.62, -0.1), (-0.4, -0.1), (-0.85, -0.7), (-0.2, -0.7)]) * r
    else:
        a = np.arange(8) / 8 * 2 * math.pi + seed
        o = np.c_[np.cos(a), np.sin(a)] * r * (1 + rng.normal(0, 0.035, 8))[:, None]
    h = 0.0085 if kind in (1, 4) else 0.007
    mid = o.mean(0)
    ring = lambda k, z: flatwise((o - mid) * k + mid, z)
    ice = {0: srgb(("#d8d0bc", "#b04038", "#d8d0bc", "#7f9c6c")[seed % 4], "trim"), 1: dim(DOUGH, tone), 2: dim(srgb("#d6c8a8", "linoleum"), tone), 3: srgb("#6f8f5c", "trim"), 4: dim(BAKED, tone * 0.9)}[kind]
    base = dim(BAKED if kind == 4 else DOUGH, tone)
    loops(p, [ring(1.0, 0.0), ring(0.86, h)], "linoleum", [dim(base, 0.6), dim(base, 1.02)], smooth=kind in (1, 4))
    p.poly(ring(0.86, h), "trim" if kind in (0, 3) else "linoleum", ice)
    if kind == 1:
        with at(p, (*mid, h + 0.0002)):
            turned(p, [(r * 0.44, 0), (0.0004, 0.003)], "glaze", 7, tint=srgb(("#8a1c1c", "#a85a18")[seed % 2], "glaze"))


def rack(p: Mesh, w: float, d: float, rows: Sequence[int], missing: Sequence[int] = (), seed: int = 0) -> None:
    """A wire rack on four feet, cookies cooling on it in rows. rows: the kind in each; missing: places somebody has taken one from."""
    wire: Tint = (0.4, 0.4, 0.39, 0)
    z = 0.02
    o = oblong(-w / 2, -d / 2, w / 2, d / 2, 0.02, 2)
    rod(p, flatwise(np.vstack([o, o[:1]]), z), 0.0022, "chrome", 4, wire, caps=False)
    for i in range(1, 12):
        x = -w / 2 + w * i / 12
        rod(p, [(x, -d / 2, z), (x, d / 2, z)], 0.0011, "chrome", 3, wire, caps=False)
    for s in (-1, 1):
        for q in (-1, 1):
            rod(p, [(s * w * 0.44, q * d / 2, z), (s * w * 0.45, q * (d / 2 - 0.004), 0.0008)], 0.0022, "chrome", 3, wire)
    rng = np.random.default_rng(seed)
    n = round(w / 0.075)
    for j, kind in enumerate(rows):
        for i in range(n):
            if j * n + i in missing:
                continue
            with at(p, (-w / 2 + (i + 0.5) * w / n + float(rng.normal(0, 0.003)), -d / 2 + (j + 0.5) * d / len(rows) + float(rng.normal(0, 0.003)), z + 0.002), float(rng.uniform(-180, 180))):
                cookie(p, kind, seed * 50 + j * n + i)


def packed(p: Mesh, r: float, z: float, kinds: Sequence[int], seed: int, n: int = 9) -> None:
    """Cookies laid in a tin, one leaning on the other, in a ring and one in the middle."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        q = i / n * 2 * math.pi + seed
        with at(p, (r * 0.62 * math.cos(q), r * 0.62 * math.sin(q), z + 0.006 + float(rng.uniform(0, 0.004))), math.degrees(q) + 90, pitch=float(rng.uniform(8, 24)), roll=float(rng.uniform(8, 20))):
            cookie(p, kinds[i % len(kinds)], seed * 31 + i)
    with at(p, (0, 0, z + 0.012), seed * 40):
        cookie(p, kinds[-1], seed * 31 + 99)


# --- The range
def grate(p: Mesh) -> None:
    """A gas burner, off: an iron cap in a black bowl, an iron star to stand a kettle on."""
    turned(p, [(0.122, 0.0004), (0.114, 0.0045), (0.098, 0.001), (0.0005, 0.0012)], "enamel", 14, tint=(0.035, 0.034, 0.034, 0))
    turned(p, [(0.048, 0.001), (0.044, 0.018), (0.0005, 0.024)], "metal", 9, tint=(0.2, 0.19, 0.18, 0))
    o = oblong(-0.108, -0.108, 0.108, 0.108, 0.06, 2)
    rod(p, flatwise(np.vstack([o, o[:1]]), 0.027), 0.006, "metal", 3, IRON, caps=False)
    for k in range(8):
        q = k * math.pi / 4
        far, near = (0.108 if k % 2 == 0 else 0.124), (0.03 if k % 2 == 0 else 0.066)
        c, s = math.cos(q), math.sin(q)
        rod(p, [(far * c, far * s, 0.027), (near * c, near * s, 0.0285)], [0.0055, 0.004], "metal", 3, IRON, caps=False)
        if k % 2:
            rod(p, [(far * c, far * s, 0.024), (far * c * 0.98, far * s * 0.98, 0.001)], 0.0045, "metal", 3, IRON, caps=False)


def range_(a: Asset) -> None:
    """White enamel of 1950, an oven at the left, a place for pans at the right; over its back a lamp under a lip, which is what she leaves on at night."""
    p, w, f, z = a.near, 0.452, -0.625, 0.915
    with on(p, "N", STOVE, Y1):
        first = mark(p)
        o = lambda g, h: flatwise(oblong(-w + g, f + g, w - g, -0.014 - max(g, 0) * 0.3, (max(0.05 - g, 0.004), 0.002, 0.002, max(0.05 - g, 0.004)), 3), h)
        loops(p, [o(0.05, 0.0), o(0.05, 0.1)], "paint", (0.05, 0.05, 0.048, 0))
        loops(p, [o(0.004, 0.1), o(0, 0.106), o(0, z - 0.04), o(0.004, z - 0.034)], "enamel", WHITE)
        loops(p, [o(0.004, z - 0.034), o(-0.004, z - 0.032), o(-0.008, z - 0.022), o(-0.007, z - 0.008), o(-0.002, z - 0.001), o(0.007, z), o(0.022, z), o(0.027, z - 0.004)], "enamel", dim(WHITE, 1.03), cap=True)
        top = z - 0.004
        # Doors: oven, warming place, and a drawer under each
        seam = lambda x0, z0, x1, z1: loops(p, [upright(oblong(x0 - 0.0035, z0 - 0.0035, x1 + 0.0035, z1 + 0.0035, 0.018, 2), f - 0.0008), upright(oblong(x0 + 0.004, z0 + 0.004, x1 - 0.004, z1 - 0.004, 0.014, 2), f - 0.0008)], "rubber", (0.25, 0.24, 0.23, 0), smooth=False)
        for x0, z0, x1, z1, long in ((-0.425, 0.305, 0.075, 0.772, 0.34), (0.092, 0.305, 0.425, 0.772, 0.2), (-0.425, 0.125, 0.075, 0.288, 0.34), (0.092, 0.125, 0.425, 0.288, 0.2)):
            seam(x0, z0, x1, z1)
            face = pillow(p, x0, z0, x1, z1, f, 0.026, 0.016, 0.011, 0.006, "enamel", WHITE, 2)
            m, hz = (x0 + x1) / 2, z1 - 0.055
            handle(p, m - long / 2, m + long / 2, hz, face(m, hz) + 0.003, 0.042)
        # Where cloth and hands have rubbed, the white is thin and grey; heat has yellowed it round the burners
        age(p, first, lambda x, y, h: 1 - np.outer(0.10 * np.clip(0.3 - h, 0, 0.2) / 0.2 + 0.05 * (h > z - 0.01) * np.exp(-((np.abs(x) - 0.27) ** 2) / 0.02) + 0.02 * np.sin(x * 9 + h * 7), (0.5, 1.0, 1.9)))
        for x, h, r in ((-0.449, 0.33, 0.006), (0.436, 0.118, 0.008), (-0.41, 0.292, 0.004)):  # chips, black iron under them
            with at(p, (x, f - (0.0005 if h < 0.3 else 0.0), h), pitch=90):
                p.poly([(q * 0.8, s, 0.0006) for q, s in blob(0, 0, r, round(r * 999), 7)], "metal", IRON)
        # Five taps along the front, white with a black pointer on a chrome ring
        for i, x in enumerate((-0.33, -0.21, 0.0, 0.21, 0.33)):
            with at(p, (x, f, 0.823), roll=(0, 0, 0, 0, 0)[i]), at(p, pitch=90):
                turned(p, [(0.0255, 0), (0.0245, 0.004), (0.019, 0.006)], "chrome", 10, tint=CHROME)
                turned(p, [(0.0185, 0.005), (0.0165, 0.021), (0.0004, 0.022)], "plastic", 9, tint=RED)
                p.box((-0.0038, -0.0165, 0.018), (0.0038, 0.0165, 0.03), "plastic", RED, skip="b")
                level(p, -0.0009, 0.006, 0.0009, 0.0155, 0.0303, "plastic", srgb("#d8d0bc", "plastic"))
        for x, y in ((-0.27, -0.185), (-0.27, -0.455), (0.27, -0.185), (0.27, -0.455)):
            with at(p, (x, y, top)):
                grate(p)
        with at(p, (0, -0.32, top)):  # the middle: a lid of enamel that folds back over a griddle
            soft(p, (-0.115, -0.235, 0), (0.115, 0.2, 0.011), 0.008, "enamel", WHITE, 2)
            rod(p, [(-0.05, -0.2, 0.011), (-0.048, -0.204, 0.022), (0.048, -0.204, 0.022), (0.05, -0.2, 0.011)], 0.0045, "chrome", 5, CHROME, caps=False)
        # Its back: up, and out over the lamp in one sheet
        sec = np.array([(-0.012, 0.0), (-0.012, 0.318), (-0.02, 0.327), (-0.125, 0.327), (-0.142, 0.321), (-0.150, 0.308), (-0.150, 0.292), (-0.143, 0.283), (-0.115, 0.262), (-0.092, 0.232), (-0.08, 0.195), (-0.076, 0.15), (-0.074, 0.0)])
        c = np.array([-0.07, 0.16])
        side = lambda x, k: np.c_[np.full(len(sec), x), (sec - c) * k + c + (0, z - 0.003)]
        first = mark(p)
        loops(p, [side(-w + 0.001, 0.95), side(-w + 0.004, 0.985), side(-w + 0.012, 1.0), side(w - 0.012, 1.0), side(w - 0.004, 0.985), side(w - 0.001, 0.95)], "enamel", WHITE, cap=True, first=True)
        age(p, first, lambda x, y, h: 1 - np.outer(0.12 * np.exp(-((x / 0.2) ** 2 + ((h - z - 0.29) / 0.05) ** 2)), (0.4, 1.0, 1.8)))
        with at(p, (0, -0.0765, z + 0.095)):
            clock_face(p, 0.044, 11, 52)
        for x in (-0.12, 0.12):
            with at(p, (x, -0.075, z + 0.095), pitch=90):
                turned(p, [(0.021, 0), (0.02, 0.004), (0.014, 0.006)], "chrome", 10, tint=CHROME)
                turned(p, [(0.0135, 0.005), (0.012, 0.018), (0.0004, 0.02)], "plastic", 9, tint=RED)
        rod(p, [(-0.40, -0.0765, z + 0.03), (0.40, -0.0765, z + 0.03)], 0.0028, "chrome", 4, CHROME)
        # The lamp: a stick of milk glass under the lip, hottest in its middle
        n, m = 11, 6
        u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-0.35, math.pi + 0.55, m))
        hot = (np.exp(-((u / 0.62) ** 2))).ravel()
        x, q = u.ravel() * 0.17, v.ravel()
        k = np.sqrt(np.clip(1 - (u.ravel() * 0.97) ** 6, 0.05, 1))
        verts = np.c_[x, -0.112 - 0.0165 * k * np.sin(q), z + 0.243 - 0.0165 * k * np.cos(q)]
        faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m - 1) for i in range(n - 1)]
        p.add(verts, faces, "lit", np.c_[np.ones(len(x)), 0.50 + 0.22 * hot, 0.17 + 0.24 * hot, (0.7 + 3.3 * hot) / 8], smooth=True)
        for s in (-1, 1):
            rod(p, [(s * 0.166, -0.111, z + 0.243), (s * 0.186, -0.111, z + 0.243)], 0.0185, "chrome", 9, CHROME)
        a.lamp("table", (0, -0.24, z + 0.225), 0.18, (1, 0.46, 0.13), 0.06, "kitchen")
        # On its ledge: salt, pepper, dripping in a can, matches
        with at(p, (0, -0.07, z + 0.324)):
            for x, dye, holes in ((-0.30, "#d8d0bc", 3), (-0.245, "#a83428", 2)):
                turned(p, [(0.018, 0), (0.0215, 0.006), (0.0205, 0.03), (0.0145, 0.045)], "enamel", 9, (x, 0, 0), srgb(dye, "enamel"))
                turned(p, [(0.015, 0.045), (0.014, 0.053), (0.008, 0.059), (0.0004, 0.06)], "chrome", 9, (x, 0, 0), CHROME)
            turned(p, [(0.039, 0), (0.039, 0.068), (0.0415, 0.07), (0.041, 0.079), (0.034, 0.084), (0.006, 0.086), (0.0125, 0.098), (0.0004, 0.106)], "metal", 11, (0.31, 0, 0), srgb("#b8b4ac", "metal"))
            with at(p, (0.215, 0.004, 0), 24):
                p.box((-0.028, -0.018, 0), (0.028, 0.018, 0.016), "paper", ink("#a83a30"), skip="b")
        a.solid_box(-w - 0.01, f - 0.03, w + 0.01, 0, 1.24)
        with at(p, (0.27, -0.455, top + 0.032), -38):
            kettle(p)
        towel_red(p, f)


def kettle(p: Mesh) -> None:
    """Whistled a moment ago. Polished steel, a wooden grip; its spout toward -y and x."""
    first = mark(p)
    turned(p, [(0.088, 0), (0.096, 0.004), (0.101, 0.02), (0.1, 0.045), (0.09, 0.08), (0.07, 0.105), (0.047, 0.118)], "chrome", 18, tint=(0.5, 0.5, 0.5, 0))
    age(p, first, lambda x, y, z: 1 - np.outer(0.35 * np.exp(-((z / 0.02) ** 2)), (0.6, 0.9, 1.3)))
    turned(p, [(0.046, 0.118), (0.047, 0.122), (0.03, 0.13), (0.009, 0.134), (0.007, 0.142)], "chrome", 14, tint=(0.52, 0.52, 0.52, 0))
    turned(p, [(0.008, 0.141), (0.013, 0.147), (0.012, 0.156), (0.0004, 0.16)], "plastic", 9, tint=BLACK)
    way = bend([(0.078, 0, 0.055), (0.108, 0, 0.075), (0.125, 0, 0.105), (0.146, 0, 0.12)], 2)
    rod(p, way, np.linspace(0.022, 0.0115, len(way)), "chrome", 9, (0.5, 0.5, 0.5, 0), caps=False)
    turned(p, [(0.0125, -0.004), (0.013, 0.003), (0.0095, 0.006)], "chrome", 8, (0.147, 0, 0.12), CHROME)
    bail = bend([(-0.072, 0, 0.1), (-0.083, 0, 0.145), (-0.06, 0, 0.2), (0, 0, 0.218), (0.06, 0, 0.2), (0.083, 0, 0.145), (0.072, 0, 0.1)], 2)
    rod(p, bail, 0.0035, "chrome", 5, CHROME, caps=False)
    rod(p, bail[4:9], [0.009, 0.0115, 0.012, 0.0115, 0.009], "plastic", 8, BLACK)
    STEAM[:] = [[round(float(q), 3) for q in p.world((0.152, 0, 0.135))] + [0.06]]  # a spout: its own thin jet


def towel_red(p: Mesh, f: float) -> None:
    """Linen with two red stripes, over the oven's handle; the other end of its week."""
    white, red = srgb("#cfc6b0", "cloth_plain"), srgb("#8f3028", "cloth_plain")
    with at(p, (-0.21, f - 0.032 - 0.042 + 0.003, 0.717)):
        over_rail(p, 0.23, 0.34, 0.24, 0.0085, "cloth_plain", lambda i, j: red if i in (1, 7) or j in (10,) else dim(white, 1 + 0.02 * ((i + j) % 2)), 9, 12, 3, 0.014, 0.0035, wall=0.03)


# --- The refrigerator
def fridge(a: Asset) -> None:
    """Round-shouldered, one door with a lever like a safe's. It has outlived the man who carried it in. On it a radio and what is packed already."""
    p, w, h, d = a.near, 0.37, 1.53, 0.57
    with on(p, "S", COLD, FRONT), at(p, (0, -0.045, 0)):  # x runs toward the gable: the lever is on the side of the counter, the hinges are by the wall, a door's thickness off it
        first = mark(p)
        r = (0.03, 0.135, 0.135, 0.03)
        ring = lambda g, y: upright(oblong(-w + g, 0.05 + g, w - g, h - g, [max(q - g, 0.004) for q in r], (2, 6, 6, 2)), y)
        loops(p, [ring(0.05, 0), ring(0.012, -0.012), ring(0, -0.05), ring(0, -d + 0.02), ring(0.004, -d + 0.008), ring(0.012, -d)], "enamel", WHITE)
        loops(p, [ring(0.012, -d), ring(0.016, -d - 0.012)], "rubber", (0.5, 0.48, 0.44, 0), cap=True)
        face = pillow(p, -w + 0.002, 0.225, w - 0.002, h - 0.002, -d - 0.01, 0.075, (0.024, 0.133, 0.133, 0.024), 0.034, 0.02, "enamel", WHITE, (2, 6, 6, 2))
        pillow(p, -w + 0.004, 0.062, w - 0.004, 0.214, -d - 0.01, 0.045, 0.024, 0.02, 0.004, "enamel", WHITE, 2)
        age(p, first, lambda x, y, z: 1 - np.outer(0.09 * np.exp(-(((x + 0.27) / 0.09) ** 2 + ((z - 0.98) / 0.2) ** 2)) + 0.1 * np.clip(0.35 - z, 0, 0.3) / 0.3 + 0.02 * np.sin(x * 8 + 3 * np.sin(z * 5)), (0.6, 1.0, 1.8)))
        for x in (-w + 0.06, w - 0.06):
            for y in (-0.06, -d + 0.05):
                turned(p, [(0.018, 0), (0.016, 0.055)], "rubber", 7, (x, y, 0))
        for i in range(4):  # slots for its breath
            quad(p, -0.16, 0.112 + 0.016 * i, 0.16, 0.117 + 0.016 * i, "rubber", (0.3, 0.3, 0.3, 0), -d - 0.0597)
        # The lever, on a plate as long as a hand
        x, z = -0.285, 0.98
        y = face(x, z) + 0.004
        with at(p, (x, y, z)):
            pillow(p, -0.024, -0.115, 0.024, 0.115, 0.002, 0.014, 0.022, 0.006, 0.0, "chrome", CHROME, 2)
            way = bend([(0, -0.008, 0.075), (0.002, -0.034, 0.066), (0.006, -0.05, 0.02), (0.008, -0.056, -0.05), (0.008, -0.052, -0.13), (0.008, -0.047, -0.165)], 2)
            with at(p, scale=(1.5, 1, 1)):
                rod(p, way, [0.012, 0.0125, 0.012, 0.0115, 0.011, 0.0105, 0.0105, 0.0105, 0.0105, 0.01, 0.007], "chrome", 8, (0.56, 0.56, 0.55, 0))
        for hz in (0.36, 1.33):  # hinges on the other side
            soft(p, (w - 0.006, -d - 0.055, hz - 0.03), (w + 0.006, -d - 0.005, hz + 0.03), 0.005, "chrome", CHROME)
        with at(p, (0, face(0, 1.33) - 0.0005, 1.33)):  # the maker's badge, rubbed blank
            pillow(p, -0.075, -0.013, 0.075, 0.013, 0.003, 0.007, 0.012, 0.003, 0.0, "chrome", dim(CHROME, 0.95), 2)
        # What they drew, and one of them
        stuck = lambda x, z, roll, yaw=0.0: at(p, (x, face(x, z) - 0.0028, z), yaw, roll=roll)
        with stuck(0.10, 1.08, -2.5, 1.4):
            hang(p, "prints", "crayon_tree", 0.155, 0.2, 0)
            magnet(p, 0.0, -0.0004, 0.085, "#a83a30")
        with stuck(-0.115, 1.10, 3.0, -0.8):
            framed(p, "snaps", "greatgrandchild", 0.082, 0.105, "paper", PLAIN, 0.005)
            magnet(p, 0.004, -0.001, 0.044, "#c8a030")
        with stuck(0.11, 0.88, -1.5, 0.5):
            framed(p, "snaps", "cat", 0.075, 0.095, "paper", PLAIN, 0.005)
            magnet(p, -0.004, -0.001, 0.04, "#3a6a4a")
        a.solid_box(-w, -d - 0.105, w, 0.045, 1.55)
        a.sound("fridge", (0, -0.3, 0.3))
        with at(p, (0, -0.32, h)):
            level(p, -0.225, -0.18, 0.215, 0.17, 0.0012, "lace", (0.6, 0.58, 0.52, 0))
            with at(p, (-0.10, 0.02, 0.0015), 5):
                radio(p)
            for i, (r_, t, dye, lid) in enumerate(((0.098, 0.082, "#7a1e1c", "barn"), (0.092, 0.075, "#24402e", "cookie_tin"))):
                with at(p, (0.135 + 0.004 * i, -0.02, 0.0015 + 0.0825 * i), 30 - 50 * i):
                    tin(p, r_, t, dye, lid)


def magnet(p: Mesh, x: float, y: float, z: float, hue: str) -> None:
    with at(p, (x, y, z), pitch=90):
        turned(p, [(0.01, 0), (0.01, 0.004), (0.0085, 0.006), (0.0004, 0.0066)], "plastic", 8, tint=srgb(hue, "plastic"))


def radio(p: Mesh) -> None:
    """Bakelite, brown, a round dial that is warm. It is between two stations."""
    brown = srgb("#4a2416", "plastic")
    d = 0.13
    ring = lambda g, y: upright(oblong(-0.135 + g, 0.006 + g, 0.135 - g, 0.165 - g, (max(0.015 - g, 0.002), max(0.045 - g, 0.002), max(0.045 - g, 0.002), max(0.015 - g, 0.002)), 4), y)
    loops(p, [ring(0.01, d / 2), ring(0, d / 2 - 0.012), ring(0, -d / 2 + 0.014), ring(0.004, -d / 2 + 0.004), ring(0.014, -d / 2)], "plastic", brown, cap=True, first=True)
    for x in (-0.11, 0.11):
        p.box((x - 0.01, -0.05, 0), (x + 0.01, 0.05, 0.008), "rubber", skip="bt")
    for i in range(7):  # the grille: slots with cloth behind them
        z = 0.04 + 0.0145 * i
        quad(p, -0.115, z, -0.008, z + 0.007, "cloth_plain", srgb("#8a7248", "cloth_plain"), -d / 2 - 0.0009)
        rod(p, [(-0.117, -d / 2 - 0.001, z + 0.0105), (-0.006, -d / 2 - 0.001, z + 0.0105)], 0.0032, "plastic", 4, dim(brown, 1.15))
    with at(p, (0.066, -d / 2, 0.092)):
        n = 16
        t = np.arange(n) / n * 2 * math.pi
        ring = lambda r, y: np.c_[r * np.cos(t), np.full(n, y), r * np.sin(t)]
        loops(p, [ring(0.05, 0.001), ring(0.049, -0.006), ring(0.045, -0.007), ring(0.042, -0.002)], "chrome", GILT)
        k = 0.55 + 0.45 * np.clip(-np.sin(t), -0.3, 1)
        e = np.c_[np.ones(n), 0.42 + 0.1 * k, 0.11 + 0.07 * k, 0.06 * k / 8]
        p.add(ring(0.042, -0.002), [range(n)], "lit", e)
        for i in range(9):
            q = math.radians(-120 + 30 * i)
            c, s = math.cos(q), math.sin(q)
            p.poly([(a_ * s + b * c, -0.0026, a_ * c - b * s) for a_, b in ((0.032, 0.0008), (0.032, -0.0008), (0.038, -0.0008), (0.038, 0.0008))], "plastic", BLACK)
        q = math.radians(47)
        p.poly([(a_ * math.sin(q) + b * math.cos(q), -0.0034, a_ * math.cos(q) - b * math.sin(q)) for a_, b in ((-0.008, 0.0011), (-0.008, -0.0011), (0.036, -0.0006), (0.036, 0.0006))], "plastic", RED)
    for x in (0.045, 0.088):
        with at(p, (x, -d / 2, 0.026), pitch=90):
            turned(p, [(0.0125, 0), (0.0115, 0.012), (0.0004, 0.0135)], "plastic", 9, tint=dim(brown, 1.3))


# --- Under the window
def sink(p: Mesh, x0: float, y0: float, x1: float, y1: float, m: float, e: float) -> None:
    """Cast iron, enamelled in one piece: one deep bowl, a ribbed board to drain on. m, e: where the tap stands and where the board begins. In the frame of the back wall."""
    n, rim = 2, HIGH + 0.012
    first = mark(p)
    big = lambda g, r: oblong(x0 - 0.018 + g, y0 - 0.018 + g, x1 + 0.018 - g, y1 + 0.012 - g, r, n)
    loops(p, [flatwise(big(0, 0.045), HIGH + 0.0003), flatwise(big(-0.0008, 0.045), HIGH + 0.007), flatwise(big(0.003, 0.043), rim - 0.0014), flatwise(big(0.011, 0.038), rim)], "enamel", WHITE)
    ledge = y1 - 0.075
    n = 4
    for a, b, rs in ((x0 - 0.007, e, (0, 0, 0.036, 0.036)),):
        out = oblong(a, y0 - 0.007, b, y1 + 0.001, rs, n)
        bx0, bx1 = x0 + 0.02, e - 0.016
        into = lambda g, z, r, bx0=bx0, bx1=bx1: flatwise(oblong(bx0 + g, y0 + 0.02 + g, bx1 - g, ledge - g, r, n), z)
        loops(p, [flatwise(out, rim), into(0, rim, 0.06)], "enamel", WHITE, smooth=False)
        cx, cy = (bx0 + bx1) / 2, (y0 + 0.02 + ledge) / 2
        q = into(0, 0, 0.06)[:, :2] - (cx, cy)
        drain = q / np.linalg.norm(q, axis=1, keepdims=True)
        loops(p, [into(0, rim, 0.06), into(0.0025, rim - 0.0015, 0.0585), into(0.0075, rim - 0.007, 0.057), into(0.018, HIGH - 0.13, 0.055), into(0.024, HIGH - 0.153, 0.055), into(0.04, HIGH - 0.166, 0.052), into(0.075, HIGH - 0.171, 0.05), flatwise(drain * 0.045 + (cx, cy), HIGH - 0.1755)], "enamel", WHITE)
        with at(p, (cx, cy, HIGH - 0.176)):
            turned(p, [(0.046, 0.0005), (0.042, 0.003), (0.034, 0.001), (0.0005, 0.0012)], "chrome", 10, tint=dim(CHROME, 0.9))
            for k in range(5):
                disc(p, (0.019 * math.cos(k * 1.257), 0.019 * math.sin(k * 1.257), 0.0022), 0.0045, "plastic", BLACK, 4)
    n = 2
    # The board: ribs that run toward the bowl, falling a finger's breadth
    out = oblong(e, y0 - 0.007, x1 + 0.007, y1 + 0.001, (0.036, 0.036, 0, 0), n)
    a, b, c, d = e + 0.004, x1 - 0.02, y0 + 0.012, ledge + 0.03
    loops(p, [flatwise(out, rim), flatwise(oblong(a, c, b, d, 0.0004, n), rim)], "enamel", WHITE, smooth=False)
    ribs = 9
    v = np.linspace(0, 1, ribs * 4 + 1)
    prof = np.where((np.arange(len(v)) % 4 == 2), 1.0, np.where(np.arange(len(v)) % 4 == 0, 0.0, 0.55))
    deep = lambda u: 0.004 + 0.004 * (1 - u)
    rows = [np.c_[np.full(len(v), a + (b - a) * u), c + (d - c) * v, np.where((v == 0) | (v == 1), rim, rim - deep(u) + 0.0055 * prof * (0.25 if u in (0, 1) else 1))] for u in (0, 0.08, 0.92, 1)]
    k = len(v)
    p.add(np.vstack(rows), [(j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1) for j in range(3) for i in range(k - 1)], "enamel", WHITE, smooth=True)

    def tea(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        low = np.clip((HIGH - z) / 0.17, 0, 1)
        return 1 - np.outer(0.06 * low + 0.1 * np.exp(-(((HIGH - 0.165 - z) / 0.02) ** 2)) + 0.1 * np.exp(-((x - m) ** 2 + (y - ledge) ** 2) / 0.006), (0.6, 1.0, 1.8))
    age(p, first, tea)
    # The tap: a chrome body on the ledge, a long neck that swings, two crosses
    ty = y1 - 0.034
    soft(p, (m - 0.105, ty - 0.023, rim), (m + 0.105, ty + 0.023, rim + 0.022), 0.011, "chrome", CHROME, 2)
    turned(p, [(0.021, 0), (0.017, 0.012), (0.0145, 0.022)], "chrome", 10, (m, ty, rim + 0.021), CHROME)
    rod(p, bend([(m, ty, rim + 0.03), (m, ty, rim + 0.12), (m + 0.004, ty - 0.03, rim + 0.175), (m + 0.014, ty - 0.11, rim + 0.188), (m + 0.023, ty - 0.18, rim + 0.158), (m + 0.025, ty - 0.194, rim + 0.13)], 3), 0.0105, "chrome", 8, CHROME, caps=False)
    turned(p, [(0.0005, 0.0), (0.0125, 0.0), (0.0135, 0.004), (0.0135, 0.018), (0.0105, 0.021)], "chrome", 9, (m + 0.025, ty - 0.194, rim + 0.112), CHROME)
    for s in (-1, 1):
        with at(p, (m + s * 0.082, ty, rim + 0.02), 24 * s):
            cross(p, "#a02420" if s < 0 else "#24407a")
    with at(p, (m + 0.025, ty - 0.194, rim + 0.103)):  # one drop, not yet gone
        turned(p, [(0.0003, 0), (0.003, 0.004), (0.0022, 0.008), (0.0004, 0.0105)], "ice", 6, tint=(0.9, 0.9, 0.9, 0))


def cross(p: Mesh, dot: str, k: float = 1.0) -> None:
    """A tap's handle: four arms with round ends, a button of china in the middle."""
    turned(p, [(0.018 * k, 0), (0.0115 * k, 0.02 * k), (0.0195 * k, 0.03 * k), (0.011 * k, 0.04 * k)], "chrome", 9, tint=CHROME)
    for i in range(4):
        c, s = math.cos(i * math.pi / 2), math.sin(i * math.pi / 2)
        rod(p, [(0.012 * k * c, 0.012 * k * s, 0.031 * k), (0.032 * k * c, 0.032 * k * s, 0.032 * k), (0.037 * k * c, 0.037 * k * s, 0.032 * k)], [0.005 * k, 0.0078 * k, 0.004 * k], "chrome", 5, CHROME)
    turned(p, [(0.0105 * k, 0.0395 * k), (0.008 * k, 0.043 * k), (0.0004, 0.044 * k)], "enamel", 7, tint=CHINA)
    disc(p, (0, 0, 0.0444 * k), 0.0035 * k, "plastic", srgb(dot, "plastic"), 5)


def under_the_window(a: Asset) -> None:
    p = a.near
    x0, x1, deep = WEST + 0.002, STOVE - 0.462, 0.62
    with on(p, "N", 0, Y1):
        f = carcase(p, x0, x1, deep, "r")
        m = 0.004
        for a0, a1, side in ((x0, -2.63, 1), (-2.63, -2.32, 1), (-2.32, -2.01, -1), (-2.01, -1.61, -1)):
            door(p, a0 + m, 0.1, a1 - m, 0.70, f, side)
            if a0 in (x0, -2.01):
                drawer(p, a0 + m, 0.712, a1 - m, 0.855, f)
            else:  # no drawer where the bowl is
                pillow(p, a0 + m, 0.712, a1 - m, 0.855, f, 0.02, 0.007, 0.006, 0.0, "trim", JADE, 1)
        for i, (z0, z1) in enumerate(((0.1, 0.345), (0.357, 0.54), (0.552, 0.70), (0.712, 0.855))):
            drawer(p, -1.61 + m, z0, x1 - 0.012, z1, f, 0.035 if i == 3 else 0)
        hole = (-2.64, -0.56, -1.62, -0.045)
        counter(p, x0, x1, deep, 0.0, (False, False), hole, [(-2.3, -0.62, 0.22), (-1.42, -0.5, 0.16)])
        sink(p, *hole, -2.32, -2.02)
        a.solid_box(x0, -0.645, x1, 0, 0.95)
        by_the_sink(p)
        # The one cupboard on this wall: glasses, and cups on hooks
        with at(p, (-1.43, 0, 0)):
            upper(p, 0.44, 1.42, 2.2, 0.31, 1, lambda q, z, i: glasses(q, z, i))


def by_the_sink(p: Mesh) -> None:
    """On the board two cups and two saucers, washed. A list. Soap, a brush, a plant she talks to."""
    z = HIGH + 0.012
    rose = srgb("#9c4a48", "glaze")
    with at(p, (-1.818, -0.315, z + 0.0015), 3):  # a towel folded in half to stand them on
        puff(p, (-0.145, -0.17, 0), (0.145, 0.17, 0.011), 0.005, "cloth_plain", srgb("#c3bda6", "cloth_plain"), 0.001, 1, skip="b", wob=0.002, seed=2)
        for y in (-0.13, 0.13):
            level(p, -0.143, y - 0.008, 0.143, y + 0.008, 0.0131, "cloth_plain", srgb("#4f7078", "cloth_plain"))
        for x, y, yaw in ((-0.065, -0.085, 140), (0.055, -0.06, 25)):
            with at(p, (x, y, 0.0122), yaw):
                cup(p, line=rose, over=True)
        for i, y in enumerate((0.075, 0.098)):  # the saucers lean on each other and on the tiles' side of the board
            with at(p, (-0.01 + 0.012 * i, y, 0.012 + 0.0705), pitch=-101 + 180 - 3 * i):
                saucer(p, 0.07, rose)
        with at(p, (0.122, 0.045, 0.0135), 84):
            spoon(p)
    with at(p, (-1.33, -0.42, HIGH + 0.0012), -7):  # the list: all of it done but the last
        level(p, -0.05, -0.085, 0.05, 0.085, 0, "paper", (0.98, 0.95, 0.84, 0))
        with flatly(p, 0, 0, 0.0006):
            pen = ink("#24345c")
            for i, word in enumerate(("RIBBON", "SUGAR", "TINS", "STAMPS", "MILK")):
                h = 0.058 - 0.027 * i
                end = write(p, word, -0.038, h, 0.0125, pen, pen=0.14, wob=0.12)
                if i < 4:
                    p.poly([(-0.041, -0.0012, h + 0.005), (end, -0.0012, h + 0.0072), (end, -0.0012, h + 0.0088), (-0.041, -0.0012, h + 0.0066)], "paper", pen)
        rod(p, [(0.062, -0.075, 0.004), (0.056, 0.035, 0.004), (0.0555, 0.046, 0.004)], [0.0038, 0.0038, 0.0005], "paint", 6, srgb("#b8862c"))
    with at(p, (-2.155, -0.082, z)):  # soap in a dish, a brush with a wooden handle
        turned(p, [(0.03, 0), (0.05, 0.012), (0.047, 0.0125), (0.03, 0.005), (0.0005, 0.005)], "glaze", 12, tint=srgb("#8fa88c", "glaze"))
        with at(p, (0, 0, 0.006), 12, scale=(1.35, 0.85, 1)):
            turned(p, [(0.022, 0), (0.026, 0.006), (0.022, 0.014), (0.0005, 0.0165)], "trim", 9, tint=(0.62, 0.58, 0.44, 0))
    with at(p, (-2.062, -0.085, z), 15):
        turned(p, [(0.026, 0), (0.033, 0.03), (0.033, 0.085), (0.029, 0.085), (0.028, 0.03)], "enamel", 11, tint=srgb("#c9c2ae", "enamel"))
        for q, lean, dye, long in ((0.5, 9, "#a87a48", 0.2), (2.6, 12, "#8c2620", 0.17)):
            with at(p, (0, 0, 0.012), math.degrees(q), roll=lean):
                rod(p, [(0, 0, 0), (0, 0, long * 0.75), (0, 0, long)], [0.005, 0.006, 0.0045], "oak" if q < 1 else "plastic", 6, (0.5, 0.42, 0.34, 0) if q < 1 else srgb(dye, "plastic"))
                turned(p, [(0.012, long - 0.005), (0.021, long + 0.012), (0.019, long + 0.034), (0.0005, long + 0.038)], "wool", 9, tint=srgb("#b8a47c", "wool"))
    # The window: a valance, a short curtain of crochet, three violets
    with at(p, (0, 0.045, 0)):
        for z_, r in ((2.0, 0.006), (1.585, 0.005)):
            rod(p, [(-2.795, 0.012, z_), (-1.805, 0.012, z_)], r, "chrome", 6, BRASS_C, caps=False)
        cream = srgb("#d6ccae", "curtain")
        with at(p, (0, 0.012, 0)):
            hanging(p, -2.79, -1.81, 1.845, 2.003, "curtain", cream, 1.7, 11, 0.016, 0.034, 5, 3)
            for q0, q1, s in ((-2.79, -2.36, 3), (-2.24, -1.81, 8)):
                first = len(p.faces)
                hanging(p, q0, q1, 1.155, 1.588, "lace", (0.62, 0.60, 0.53, 0), 1.35, 4, 0.014, 0.05, s, 3)
                for i in range(first, len(p.faces)):
                    p.uvs[i] = p.uvs[i] * 1.6
    for x, k, dye in ((-2.62, 1.0, "#5a4a8c"), (-2.28, 0.9, "#9a5a80"), (-1.98, 1.05, "#5a4a8c")):
        with at(p, (x, -0.004, 1.0535), x * 90):
            violet(p, k, dye)


def hanging(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str, tint: Tint, full: float, folds: int, deep: float, cell: float, seed: int, rows: int) -> None:
    """drape.curtain, one side of it, in fewer rows: short ones hardly bend on their way down."""
    x = curtain(Mesh(), x0, x1, z0, z1, mat, tint, full=full, folds=folds, deep=deep, cell=cell, seed=seed)
    nv, nu = x.shape[0] - 1, x.shape[1] - 1
    j = np.unique(np.round(np.linspace(0, nv, rows)).astype(int))
    rest = np.stack(np.meshgrid(np.linspace(0, (x1 - x0) * full, nu + 1), j / nv * (z1 - z0)), -1)
    draped(p, x[j], rest, mat, tint, mm=(1.3, 3.0))


def spoon(p: Mesh) -> None:
    with at(p, scale=(1, 0.62, 1)):
        turned(p, [(0.0005, 0.0), (0.012, 0.0015), (0.0175, 0.0045), (0.016, 0.0046), (0.0005, 0.0022)], "chrome", 10, (0.05, 0, 0), CHROME)
    rod(p, [(0.034, 0, 0.0042), (0.0, 0, 0.0065), (-0.06, 0, 0.0025), (-0.075, 0, 0.0025)], [0.0022, 0.0022, 0.0034, 0.003], "chrome", 5, CHROME)


def violet(p: Mesh, k: float, dye: str) -> None:
    """African violets: a pot in its saucer, a flat rosette of leaves with fur on them, flowers in the middle."""
    turned(p, [(0.052 * k, 0), (0.058 * k, 0.008), (0.035, 0.005)], "enamel", 11, tint=srgb("#c9c2ae", "enamel"))
    turned(p, [(0.032 * k, 0.004), (0.043 * k, 0.055), (0.047 * k, 0.055), (0.047 * k, 0.068), (0.0005, 0.06)], "concrete", 11, tint=(0.62, 0.36, 0.24, 0))
    for i in range(10):
        q, r = i * 2.4, (0.068 if i < 7 else 0.045) * k
        with at(p, (0, 0, 0.066 + 0.004 * (i // 4)), math.degrees(q)):
            a = np.linspace(0, 2 * math.pi, 8)[:-1]
            o = np.c_[r * 0.62 + 0.026 * k * np.cos(a), 0.021 * k * np.sin(a), 0.014 - 0.012 * np.cos(a) * (1 if i < 7 else -0.6)]
            v = np.vstack([o, (r * 0.62, 0, 0.018 if i < 7 else 0.022)])
            g = dim(srgb("#48663a", "wool"), (1.0, 0.8, 1.15)[i % 3])
            p.add(v, [(j, (j + 1) % 7, 7) for j in range(7)], "wool", g, smooth=True)
    for i in range(5):
        q, r = i * 2.4 + 1, 0.007 * k * math.sqrt(i + 0.5)
        with at(p, (r * math.cos(q), r * math.sin(q), 0.1 * k + 0.004 * (i % 3)), math.degrees(q), pitch=18):
            t = np.arange(5) / 5 * 2 * math.pi
            v = np.vstack([np.c_[0.0115 * np.cos(t), 0.0115 * np.sin(t), np.full(5, 0.002)], np.c_[0.005 * np.cos(t + 0.63), 0.005 * np.sin(t + 0.63), np.zeros(5)], [(0, 0, -0.012)]])
            p.add(v, [(0, 5, 1, 6, 2, 7, 3, 8, 4, 9)], "cloth_plain", srgb(dye, "cloth_plain"))
            disc(p, (0, 0, 0.0025), 0.003, "paint", srgb("#c8a830"), 5)


# --- Cupboards on the wall
def upper(p: Mesh, w: float, z0: float, z1: float, deep: float, doors: int, fill: Callable[[Mesh, float, int], None], ajar: int = -1) -> None:
    """A cupboard with glass in its doors, middle of its back at x 0, y 0. fill(p, z, i) sets the shelf at height z, seen from in front; its frame has x 0 in the middle of the cupboard, y 0 at its back."""
    t, f, inn = 0.018, -deep, dim(INSIDE, 1.0)
    p.poly([(-w / 2, 0, z0), (-w / 2, f, z0), (-w / 2, f, z1), (-w / 2, 0, z1)], "trim", dim(JADE, 0.98))
    p.poly([(w / 2, f, z0), (w / 2, 0, z0), (w / 2, 0, z1), (w / 2, f, z1)], "trim", dim(JADE, 0.98))
    p.poly([(-w / 2, 0, z0), (w / 2, 0, z0), (w / 2, f, z0), (-w / 2, f, z0)], "trim", dim(JADE, 0.9))
    a, b, c, d = -w / 2 + t, w / 2 - t, z0 + t, z1 - t
    p.poly([(a, -0.004, c), (b, -0.004, c), (b, -0.004, d), (a, -0.004, d)], "trim", inn)
    p.poly([(a, f, c), (a, -0.004, c), (a, -0.004, d), (a, f, d)], "trim", inn)
    p.poly([(b, -0.004, c), (b, f, c), (b, f, d), (b, -0.004, d)], "trim", inn)
    level(p, a, f, b, -0.004, c, "trim", inn)
    p.poly([(a, -0.004, d), (b, -0.004, d), (b, f, d), (a, f, d)], "trim", dim(inn, 0.9))
    for q in ((-w / 2, z0, a, z1), (b, z0, w / 2, z1), (a, z0, b, c), (a, d, b, z1)):
        quad(p, *q, "trim", dim(JADE, 0.9), f)
    n = 3
    for i in range(n):
        z = c + (d - c) * i / n
        if i:
            p.box((a, f + 0.035, z - 0.014), (b, -0.004, z), "trim", inn, skip="klr")
        edging(p, a, b, z - (0.0 if i else -0.001), f + (0.034 if i else 0.004), i)
        with at(p, (0, 0, z + 0.0006)):
            fill(p, z, i)
    each = (w - 0.006) / doors
    for i in range(doors):
        x0 = -w / 2 + 0.003 + each * i
        side = (1 if i % 2 == 0 else -1) if doors > 1 else -1
        door(p, x0 + 0.002, z0 + 0.004, x0 + each - 0.002, z1 - 0.004, f, side, (2, 3), 14 if i == ajar else 0)
        if i != ajar:
            u0, u1 = x0 + 0.045, x0 + each - 0.045
            p.clear(points=[(u0, f - 0.008, z0 + 0.05), (u1, f - 0.008, z0 + 0.05), (u1, f - 0.008, z1 - 0.05), (u0, f - 0.008, z1 - 0.05)])
    crown = [(0.0, z1 + 0.052), (0.034, z1 + 0.05), (0.036, z1 + 0.04), (0.026, z1 + 0.032), (0.018, z1 + 0.012), (0.004, z1 + 0.004), (0.004, z1 - 0.003), (0.0, z1 - 0.003)]
    sweep(p, [(-w / 2, 0), (-w / 2, f - 0.001), (w / 2, f - 0.001), (w / 2, 0)], crown, "trim", JADE)
    level(p, -w / 2, f, w / 2, 0, z1 + 0.0515, "trim", dim(JADE, 0.7))


def edging(p: Mesh, a: float, b: float, z: float, y: float, seed: int) -> None:
    """Paper lace along a shelf, cut in scallops, a red line in it. She changes it every spring."""
    n = max(3, round((b - a) / 0.056))
    white = (0.95, 0.92, 0.82, 0)
    for i in range(n):
        u0, u1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        m, r = (u0 + u1) / 2, (u1 - u0) / 2
        o = [(m + r * math.cos(q), z - 0.013 + 0.013 * math.sin(q)) for q in np.linspace(-math.pi, 0, 4)]
        p.poly([(q, y - 0.0006, h) for q, h in [*o, (u1, z + 0.0012), (u0, z + 0.0012)]], "paper", white)
    quad(p, a, z - 0.0085, b, z - 0.0055, "paper", ink("#a83a30"), y - 0.0012)


def glasses(p: Mesh, z: float, i: int) -> None:
    """The small cupboard, from below: tumblers upside down, the good jug, cups on hooks."""
    hues = ("#8aa08c", "#9c8a50", "#8aa08c", "#7c8ca0")
    if i == 0:
        for k in range(6):
            with at(p, (-0.155 + 0.06 * k, -0.075 - 0.075 * (k % 2) - 0.02 * (k % 3 == 1), 0)):
                tumbler(p, 0.024, 0.088, srgb(hues[k // 2 % 4], "glaze"))
    elif i == 1:
        with at(p, (-0.09, -0.14, 0), 200):
            turned(p, [(0.04, 0), (0.062, 0.05), (0.057, 0.09), (0.036, 0.125), (0.044, 0.15)], "glaze", 11, tint=srgb("#4f7078", "glaze"))
        with at(p, (0.09, -0.13, 0)):  # a nest of three
            for k, dye in enumerate((srgb("#7f9c84", "glaze"), srgb("#b89a50", "glaze"))):
                turned(p, [(0.045, 0), (0.078 - 0.004 * k, 0.05 + 0.018 * k), (0.07, 0.05 + 0.018 * k)][k:], "glaze", 12, tint=dye)
            with at(p, (0, 0, 0.041)):
                bowl(p, 0.07, 0.045, CHINA, 12, mat="enamel")
    else:
        with at(p, (0.05, -0.14, 0), -20):
            teapot(p, 0.8)


def jug(p: Mesh, r: float, h: float, tint: Tint, mat: str = "glaze") -> None:
    turned(p, [(r * 0.62, 0), (r * 0.7, 0.004), (r, h * 0.36), (r * 0.92, h * 0.6), (r * 0.6, h * 0.84), (r * 0.7, h), (r * 0.62, h), (r * 0.52, h * 0.84)], mat, 10, tint=tint)
    rod(p, bend([(r * 0.6, 0, h * 0.92), (r * 1.35, 0, h * 0.9), (r * 1.6, 0, h * 0.62), (r * 0.94, 0, h * 0.34)], 2), 0.0055, mat, 4, tint, caps=False)
    rod(p, [(-r * 0.55, 0, h * 0.9), (-r * 0.95, 0, h * 1.01)], [r * 0.3, r * 0.14], mat, 6, tint, caps=False)


def teapot(p: Mesh, k: float = 1.0) -> None:
    """Brown, with a chip nobody but she knows of."""
    t = srgb("#5a2c18", "glaze")
    with at(p, scale=k):
        turned(p, [(0.055, 0), (0.06, 0.005), (0.092, 0.05), (0.088, 0.085), (0.055, 0.115), (0.045, 0.118)], "glaze", 12, tint=t)
        turned(p, [(0.048, 0.117), (0.046, 0.123), (0.02, 0.134), (0.007, 0.137), (0.013, 0.147), (0.0004, 0.156)], "glaze", 9, tint=t)
        way = bend([(0.08, 0, 0.045), (0.12, 0, 0.065), (0.135, 0, 0.1), (0.155, 0, 0.118)], 2)
        rod(p, way, np.linspace(0.019, 0.009, len(way)), "glaze", 7, t, caps=False)
        rod(p, bend([(-0.07, 0, 0.1), (-0.12, 0, 0.115), (-0.145, 0, 0.08), (-0.12, 0, 0.04), (-0.083, 0, 0.035)], 2), 0.007, "glaze", 6, t, caps=False)


def service(p: Mesh, z: float, i: int) -> None:
    """The large cupboard, from below: what is used, the plates on edge, what was a wedding present."""
    blue = srgb("#4a6484", "glaze")
    rose = srgb("#9c4a48", "glaze")
    if i == 0:
        for k in (0, 3):  # plates in a pile, bowls in a pile
            with at(p, (-0.402, -0.145, 0.0085 * k)):
                plate(p, 0.122, blue, 14, under=False) if k == 3 else turned(p, [(0.07, 0), (0.12, 0.0155), (0.1225, 0.0265), (0.1225, 0.043)], "enamel", 14, tint=CHINA)
        with at(p, (-0.18, -0.14, 0)):  # three in one another
            for k in range(2):
                turned(p, [(0.066 + 0.005 * k, 0.03 + 0.02 * k), (0.0755, 0.046 + 0.02 * k)], "enamel", 12, tint=dim(CHINA, 0.95))
            with at(p, (0, 0, 0.04)):
                bowl(p, 0.075, 0.048, dim(CHINA, 0.96), 12, mat="enamel")
            turned(p, [(0.038, 0), (0.06, 0.019), (0.0755, 0.046)], "enamel", 12, tint=dim(CHINA, 0.95))
        for k in range(5):
            with at(p, (0.0 + 0.125 * (k % 3) + 0.02 * (k // 3), -0.085 - 0.11 * (k // 3), 0), 40 + 50 * k):
                cup(p, plain=True, line=blue)
        with at(p, (0.435, -0.15, 0), 60):
            jug(p, 0.055, 0.125, CHINA, "enamel")
    elif i == 1:
        for k in range(4):
            r = 0.108
            with at(p, (-0.41 + 0.273 * k, -0.05, 0.001), pitch=74), at(p, (0, r, 0)):
                plate(p, r, rose if k % 2 else blue, 14, under=False)
        for k in range(2):
            with at(p, (-0.28 + 0.56 * k, -0.17, 0), 60 * k + 200):
                plate(p, 0.062, rose, 9, under=False)
                with at(p, (0, 0, 0.0085)):
                    cup(p, 0.038, 0.054, plain=True, line=rose)
    else:
        with at(p, (-0.40, -0.14, 0)):
            bowl(p, 0.11, 0.1, srgb("#b89a50", "glaze"), 13, CHINA)
        with at(p, (-0.40, -0.14, 0.03)):
            bowl(p, 0.09, 0.09, srgb("#7c9484", "glaze"), 12, CHINA)
        with at(p, (-0.02, -0.14, 0), 160):
            turned(p, [(0.06, 0), (0.065, 0.004), (0.098, 0.05), (0.1, 0.075), (0.096, 0.08)], "enamel", 12, tint=CHINA)  # a tureen
            turned(p, [(0.1, 0.079), (0.096, 0.088), (0.06, 0.108), (0.014, 0.116), (0.018, 0.13), (0.0004, 0.137)], "enamel", 12, tint=CHINA)
            turned(p, [(0.1016, 0.062), (0.1022, 0.07)], "glaze", 12, tint=blue)
            for s in (-1, 1):
                rod(p, bend([(s * 0.095, 0, 0.066), (s * 0.128, 0, 0.07), (s * 0.128, 0, 0.045), (s * 0.095, 0, 0.044)], 1), 0.005, "enamel", 5, CHINA, caps=False)
        for k in range(3):
            with at(p, (0.24 + 0.095 * k, -0.11 - 0.04 * (k % 2), 0)):
                tumbler(p, 0.033, 0.12, srgb("#8c3a34", "glaze"), 10)


def across(a: Asset) -> None:
    """Against the front wall: where she bakes. Cookies cooling, tins to pack them in, and the last tin half packed."""
    p = a.near
    w, deep = 1.10, 0.50
    with on(p, "S", BAKE, FRONT):
        f = carcase(p, -w / 2, w / 2, deep, "lr")
        for i in range(3):
            x0, x1 = -w / 2 + w * i / 3 + 0.005, -w / 2 + w * (i + 1) / 3 - 0.005
            drawer(p, x0, 0.712, x1, 0.855, f)
            door(p, x0, 0.1, x1, 0.70, f, (1, 1, -1)[i])
        counter(p, -w / 2 - 0.008, w / 2 + 0.008, deep, 0.05, worn=[(0.05, -deep, 0.2)])
        soft(p, (-w / 2 - 0.008, -0.052, HIGH - 0.03), (w / 2 + 0.008, -0.036, HIGH + 0.085), 0.006, "trim", JADE)
        a.solid_box(-w / 2 - 0.012, -deep - 0.02, w / 2 + 0.012, 0, 0.95)
        upper(p, w, 1.42, 2.2, 0.3, 3, service, 1)
        with at(p, (0, 0, HIGH + 0.0005)):
            canisters(p)
            with at(p, (0.32, -0.335, 0), 2):
                rack(p, 0.42, 0.275, (0, 1, 4, 3), (5, 16, 17), 1)
            with at(p, (-0.085, -0.335, 0), -3):
                rack(p, 0.35, 0.265, (2, 0, 1, 2), (0, 1, 2, 6), 2)
            with at(p, (-0.405, -0.36, 0)):  # the last one: paper in it, a layer, and her hand went no further
                tin(p, 0.105, 0.085, "#24406e", open_=True)
                frill(p, 0.104, 0.012, 0.098, (0.98, 0.95, 0.86, 0), 4)
                disc(p, (0, 0, 0.05), 0.094, "paper", (0.9, 0.87, 0.78, 0), 14)
                packed(p, 0.1, 0.059, (0, 1, 2), 3, 5)
        with at(p, (-w / 2, -0.155, 2.14), -90):
            cards(p)
        # On top of the cupboard, where only a grandson reaches: a roaster, a cake tin
        with at(p, (0, 0, 2.2525)):
            with at(p, (-0.3, -0.16, 0), 8, scale=(1.35, 0.9, 1)):
                turned(p, [(0.1, 0), (0.125, 0.012), (0.13, 0.055), (0.137, 0.057), (0.137, 0.063), (0.125, 0.07), (0.1, 0.1), (0.05, 0.112), (0.0005, 0.114)], "enamel", 18, tint=srgb("#22304a", "enamel"))
            with at(p, (0.27, -0.16, 0)):
                turned(p, [(0.135, 0), (0.135, 0.012), (0.122, 0.014), (0.122, 0.10), (0.108, 0.115), (0.0005, 0.12)], "metal", 18, tint=srgb("#b0aca2", "metal"))


def cards(p: Mesh) -> None:
    """What the post has brought, on a ribbon down the side of the cupboard; the lowest place is still free."""
    red = srgb("#b83a34", "cloth_plain")
    p.box((-0.011, -0.0016, -0.70), (0.011, 0, 0), "cloth_plain", red, skip="k")
    for i, (kind, name, w, h, dx, roll) in enumerate((("wares", "card_church", 0.15, 0.112, 0.006, 2.0), ("wares", "card_robin", 0.088, 0.122, -0.012, -3.0), ("prints", "card", 0.14, 0.092, 0.01, 1.2), ("wares", "card_candle", 0.082, 0.114, -0.004, -1.5))):
        with at(p, (dx, -0.004, -0.085 - 0.148 * i), 5 - 4 * (i % 3), roll=roll):
            framed(p, kind, name, w, h, "paper", (0.95, 0.92, 0.82, 0), 0.004)
            p.box((-0.004, -0.006, h / 2 - 0.008), (0.004, 0.002, h / 2 + 0.012), "oak", (0.6, 0.5, 0.4, 0), skip="b")
    for s in (-1, 1):  # its bow
        rod(p, bend([(0, -0.006, 0), (s * 0.035, -0.012, 0.022), (s * 0.045, -0.012, -0.004), (0, -0.007, 0)], 1), [0.003, 0.0085, 0.007, 0.003], "cloth_plain", 4, red, caps=False)


def canisters(p: Mesh) -> None:
    """Flour, sugar, coffee, tea: cream enamel, red lids, each smaller than the last."""
    cream, red, x = srgb("#d2c8a8", "enamel"), srgb("#8c2620", "enamel"), 0.51
    for word, r, h in (("FLOUR", 0.07, 0.185), ("SUGAR", 0.062, 0.16), ("COFFEE", 0.054, 0.135), ("TEA", 0.046, 0.11)):
        x -= r + 0.006
        with at(p, (x, -0.055 - r - 0.004, 0)):
            turned(p, [(r * 0.97, 0), (r, 0.004), (r, h - 0.002)], "enamel", 20, tint=cream)
            turned(p, [(r + 0.0009, 0.012), (r + 0.0009, 0.017)], "enamel", 20, tint=red)
            turned(p, [(r + 0.003, h - 0.011), (r + 0.003, h + 0.006), (r * 0.9, h + 0.014), (0.012, h + 0.016), (0.016, h + 0.03), (0.0004, h + 0.036)], "enamel", 20, tint=red)
            step = 0.0135 / r
            for i, ch in enumerate(word):
                with at(p, yaw=math.degrees((i - (len(word) - 1) / 2) * step)), at(p, (0, -r - 0.0009, 0)):
                    write(p, ch, 0.0014, h * 0.5, 0.013, red, 0, 0.17, mat="enamel", middle=True)
        x -= r


# --- Her table
def table(a: Asset) -> None:
    """For one. The top like cracked ice, a band of chrome round it; laid with what an evening alone needs."""
    p, x0, y0, x1, y1, z = a.near, 1.195, 4.59, 1.79, 5.19, 0.745
    o = oblong(x0, y0, x1, y1, 0.055, 3)
    p.poly(flatwise(oblong(x0 + 0.003, y0 + 0.003, x1 - 0.003, y1 - 0.003, 0.052, 3), z), "plastic", srgb("#aeaa9c", "plastic"))
    band = [(-0.006, z + 0.0004), (-0.003, z + 0.002), (0.0025, z - 0.002), (0.0025, z - 0.01), (0.0004, z - 0.012), (0.0004, z - 0.015), (0.0028, z - 0.017), (0.0028, z - 0.034), (-0.012, z - 0.038)]
    sweep(p, o, band, "chrome", CHROME, True)
    p.box((x0 + 0.05, y0 + 0.05, z - 0.075), (x1 - 0.05, y1 - 0.05, z - 0.03), "trim", (0.4, 0.38, 0.33, 0), skip="t")
    for sx, x in ((-1, x0 + 0.055), (1, x1 - 0.055)):
        for sy, y in ((-1, y0 + 0.055), (1, y1 - 0.055)):
            rod(p, [(x, y, z - 0.035), (x, y, 0.45), (x + sx * 0.012, y + sy * 0.012, 0.012)], 0.0145, "chrome", 9, CHROME, caps=False)
            turned(p, [(0.018, 0), (0.0185, 0.012), (0.015, 0.02)], "rubber", 8, (x + sx * 0.012, y + sy * 0.012, 0))
    a.solid_box(x0, y0 - 0.04, x1 + 0.01, y1, 0.75)
    # She sat at its left, looking at the wall with the pictures; the chair is pushed back and stands as she left it
    with at(p, (0.985, 4.985, 0), 78):
        chair(p)
        a.solid_circle((0, 0), 0.2, 0.84)
    with at(p, (0, 0, z + 0.0008)):
        with at(p, (1.355, 4.94, 0), -90):  # x to the right as she sees it, y away from her
            mat_ = srgb("#4f6a58", "cloth_plain")
            soft(p, (-0.19, -0.125, 0), (0.19, 0.125, 0.0035), 0.002, "cloth_plain", mat_)
            with at(p, (0.115, 0.055, 0.0036), 40):  # her tea, not finished
                saucer(p, 0.07, srgb("#9c4a48", "glaze"))
                with at(p, (0, 0, 0.0085)):
                    cup(p, line=srgb("#9c4a48", "glaze"), full=srgb("#5a2c10", "glaze"))
            with at(p, (-0.045, -0.02, 0.0036), 8):
                crossword(p)
            with at(p, (-0.125, 0.045, 0.0062), -24):
                spectacles(p)
        with at(p, (1.62, 4.87, 0), -80):
            pills(p)
        with at(p, (1.70, 5.08, 0), 40):  # one tin more, with a name on it
            tin(p, 0.075, 0.07, "#24402e", "card")
            tag(p, "MARK", 0.075, 0.037)
        with at(p, (1.47, 4.645, 0), 4):
            napkins(p)
    with on(p, "S", 1.5, 4.55, 1.46, 0.5):
        framed(p, "prints", "cottage", 0.40, None, "walnut", PLAIN, 0.03, 0.028)
    with on(p, "E", 1.80, 4.80, 1.55, -0.6):
        framed(p, "snaps", "beach", 0.21, 0.16, "chrome", GILT, 0.013)


def tag(p: Mesh, name: str, r: float, z: float) -> None:
    """A name on a card, tied round a tin with ribbon."""
    red = srgb("#8f2c28", "cloth_plain")
    turned(p, [(r + 0.0012, z - 0.006), (r + 0.0016, z), (r + 0.0012, z + 0.006)], "cloth_plain", 18, tint=red)
    with at(p, (0, -r - 0.004, z), roll=7):
        p.poly([(-0.024, 0, -0.03), (0.024, 0, -0.03), (0.024, 0, -0.008), (0.014, 0, 0.0), (-0.014, 0, 0.0), (-0.024, 0, -0.008)], "paper", (0.98, 0.94, 0.82, 0))
        write(p, name, 0, -0.0235, 0.011, ink("#24345c"), -0.0006, 0.14, 0.1, middle=True)
    for s in (-1, 1):
        rod(p, bend([(0, -r - 0.003, z), (s * 0.018, -r - 0.012, z + 0.012), (s * 0.03, -r - 0.008, z + 0.002), (0, -r - 0.004, z)], 2), 0.0028, "cloth_plain", 4, red, caps=False)


def crossword(p: Mesh) -> None:
    """The paper folded small, the puzzle outward, a pencil on it."""
    for i in range(3):
        p.box((-0.085 + 0.001 * i, -0.105, 0.0008 * i), (0.085 - 0.001 * i, 0.105 - 0.001 * i, 0.0008 * i + 0.0007), "paper", dim((0.86, 0.83, 0.73, 0), 0.85 + 0.075 * i), skip="b")
    z = 0.0026
    n, s = 11, 0.0105
    x0, y0 = -0.075, -0.035
    level(p, x0 - 0.001, y0 - 0.001, x0 + n * s + 0.001, y0 + n * s + 0.001, z, "paper", ink("#3a3834"))
    rng = np.random.default_rng(24)
    dark = {(j, i) for j, i in zip(rng.integers(0, n, 16), rng.integers(0, n, 16), strict=True)}
    dark |= {(n - 1 - j, n - 1 - i) for j, i in dark}
    for j in range(n):
        run = 0
        for i in range(n + 1):  # white squares in strips, thin lines between them
            if i == n or (j, i) in dark:
                if i > run:
                    level(p, x0 + run * s + 0.0006, y0 + j * s + 0.0006, x0 + i * s - 0.0006, y0 + (j + 1) * s - 0.0006, z + 0.0006, "paper", (0.9, 0.87, 0.77, 0))
                run = i + 1
    for i in range(1, n):
        level(p, x0 + i * s - 0.0005, y0, x0 + i * s + 0.0005, y0 + n * s, z + 0.0012, "paper", ink("#4a4742"))
    for i in range(8):  # the clues
        level(p, 0.047, -0.03 + 0.013 * i, 0.047 + 0.028 * (0.7 + 0.15 * (i * 7 % 3)), -0.0282 + 0.013 * i, z + 0.0006, "paper", ink("#6a675e"))
    for i in range(6):
        level(p, -0.075, -0.045 - 0.0095 * i, 0.072 - 0.02 * (i * 5 % 3), -0.0432 - 0.0095 * i, z + 0.0006, "paper", ink("#6a675e"))
    rod(p, [(0.03, -0.09, z + 0.004), (-0.028, 0.022, z + 0.004), (-0.033, 0.0315, z + 0.004)], [0.0038, 0.0038, 0.0004], "paint", 6, srgb("#a86a20"))


def spectacles(p: Mesh) -> None:
    """Folded, lying on their glasses."""
    t = srgb("#6a4a34", "plastic")
    for s in (-1, 1):
        o = np.array([(s * 0.034 + 0.026 * math.cos(q), 0.0, 0.021 + 0.02 * math.sin(q) + 0.004 * math.cos(q) * s) for q in np.linspace(0, 2 * math.pi, 10)])
        rod(p, o, 0.0021, "plastic", 3, t, caps=False)
        rod(p, [(s * 0.06, 0.0, 0.03), (s * 0.063, 0.006, 0.031), (s * 0.03, 0.012, 0.028), (-s * 0.045, 0.011 + 0.003 * s, 0.022), (-s * 0.06, 0.011 + 0.003 * s, 0.014)], [0.002, 0.0022, 0.0018, 0.002, 0.0026], "plastic", 4, t)
    rod(p, [(-0.009, 0, 0.026), (0, -0.003, 0.03), (0.009, 0, 0.026)], 0.0022, "plastic", 5, t, caps=False)


def pills(p: Mesh) -> None:
    """Seven small doors. Sunday and Monday stand open and are empty; Tuesday's is open too, and is not."""
    s, blue = 0.0255, srgb("#6f93ac", "plastic")
    pale = srgb("#a9b8c0", "plastic")
    w = 7 * s
    p.box((-w / 2, -0.017, 0), (w / 2, 0.017, 0.004), "plastic", blue, skip="b")
    for i in range(8):
        x = -w / 2 + i * s
        p.box((x - 0.0009, -0.017, 0.004), (x + 0.0009, 0.017, 0.02), "plastic", blue, skip="b")
    for y in (-0.017, 0.0155):
        p.box((-w / 2, y, 0.004), (w / 2, y + 0.0015, 0.02), "plastic", blue, skip="b")
    for i, ch in enumerate("SMTWTFS"):
        x = -w / 2 + (i + 0.5) * s
        with at(p, (x, 0.017, 0.0205), pitch=(108, 114, 101, 0, 0, 0, 0)[i]):
            p.box((-s / 2 + 0.0012, -0.0345, 0), (s / 2 - 0.0012, 0, 0.0026), "plastic", pale, skip="" if i < 3 else "b")
            with flatly(p, 0, -0.0235, 0.0028):
                write(p, ch, 0, 0, 0.0125, srgb("#1c2a4a", "plastic"), 0, 0.17, mat="plastic", middle=True)
    for dx, dy, dye, q in ((-0.004, -0.005, "#d8d4c8", 0), (0.005, 0.003, "#b8503c", 1), (-0.003, 0.008, "#d0b050", 2)):
        with at(p, (dx - 1 * s, dy, 0.0042), 40 * q):
            turned(p, [(0.0032, 0), (0.0036, 0.0012), (0.0032, 0.0026), (0.0004, 0.003)], "trim", 7, tint=srgb(dye, "trim"))


def napkins(p: Mesh) -> None:
    for s in (-1, 1):
        with at(p, (0, s * 0.021, 0), pitch=-4 * s):
            t = np.linspace(0, math.pi, 8)
            o = np.array([(-0.06, 0), (0.06, 0), *((0.06 * math.cos(q), 0.045 + 0.04 * math.sin(q)) for q in t)])
            for y, turn in ((-0.0008, 1), (0.0008, -1)):
                p.poly([(x, y, z) for x, z in o][::turn], "chrome", CHROME)
    for i in range(6):
        with at(p, (0.002 * (i % 3), -0.013 + 0.005 * i, 0.001), pitch=2 - i):
            p.box((-0.055, -0.0012, 0), (0.055, 0.0012, 0.098), "paper", (0.98, 0.96, 0.9, 0), skip="b")


def chair(p: Mesh) -> None:
    """Bent chrome tube and red vinyl; on the seat a pad she crocheted, squashed flat."""
    red, tube_ = srgb("#7c2622", "plastic"), CHROME
    for s in (-1, 1):
        way = bend([(s * 0.2, 0.235, 0.012), (s * 0.186, 0.185, 0.36), (s * 0.182, 0.15, 0.408), (s * 0.182, -0.13, 0.408), (s * 0.186, -0.172, 0.36), (s * 0.2, -0.205, 0.012)], 2)
        p.tube(way, 0.0112, "chrome", 9, tube_, caps=False)
        for y in (0.235, -0.205):
            turned(p, [(0.0145, 0), (0.0145, 0.025)], "rubber", 6, (s * 0.2, y, 0))
    rod(p, [(-0.182, 0.06, 0.408), (0.182, 0.06, 0.408)], 0.008, "chrome", 5, tube_, caps=False)
    back = bend([(-0.186, 0.12, 0.4), (-0.186, 0.185, 0.47), (-0.184, 0.215, 0.62), (-0.172, 0.245, 0.8), (-0.12, 0.252, 0.852), (0.12, 0.252, 0.852), (0.172, 0.245, 0.8), (0.184, 0.215, 0.62), (0.186, 0.185, 0.47), (0.186, 0.12, 0.4)], 2)
    p.tube(back, 0.0112, "chrome", 9, tube_, caps=False)
    o = oblong(-1, -1, 1, 1, 0.46, 4)
    o = np.c_[o[:, 0] * (0.205 - 0.018 * o[:, 1]), o[:, 1] * 0.2]
    ring = lambda k, z: flatwise(o * k, z)
    loops(p, [ring(0.98, 0.418), ring(1.01, 0.434), ring(0.97, 0.454), ring(0.8, 0.461)], "plastic", [dim(red, 0.6), red, dim(red, 1.05), red], cap=True, first=True)
    rod(p, np.vstack([ring(1.012, 0.4345), ring(1.012, 0.4345)[:1]]), 0.0042, "plastic", 5, dim(red, 0.55), caps=False)  # its welt
    with at(p, (0, 0.226, 0.735), pitch=-8):
        q = oblong(-0.17, -0.125, 0.17, 0.125, 0.075, 4)
        sheet_ = lambda k, y: np.c_[q[:, 0] * k, np.full(len(q), y) - 0.02 * (q[:, 0] * k / 0.17) ** 2 * (y < 0), q[:, 1] * k]
        loops(p, [sheet_(1.0, 0.004), sheet_(1.0, -0.01), sheet_(0.88, -0.024), sheet_(0.45, -0.031)], "plastic", [dim(red, 0.8), red, dim(red, 1.06), red], cap=True, first=True)
    dyes = [srgb(c, "wool") for c in ("#6a7c5c", "#c8b890", "#8a4a42", "#c8b890", "#6a7c5c")]
    for k, (r1, r0) in enumerate(((0.165, 0.135), (0.135, 0.1), (0.1, 0.065), (0.065, 0.03), (0.03, 0.0005))):
        first = [(0.158, 0.459), (0.168, 0.464), (0.165, 0.470)] if k == 0 else [(r1, 0.47)]
        turned(p, [*first, ((r0 + r1) / 2, 0.473), (r0, 0.4695)], "wool", 14, tint=dyes[k])


# --- On the walls and the floor
def calendar(p: Mesh) -> None:
    """From the bank, or the coal man: a snow scene, December 1996, and one day with a ring round it."""
    w, h = 0.27, 0.40
    for i in range(3):
        p.box((-w / 2 + 0.001 * i, -0.0014 * (i + 1), -h / 2), (w / 2 - 0.001 * i, -0.0014 * i, h / 2), "paper", dim((0.96, 0.93, 0.83, 0), 0.8 + 0.1 * i), skip="k")
    y = -0.0044
    with at(p, (0, 0, 0.105)):
        hang(p, "prints", "skaters", w - 0.026, 0.165, y - 0.0008)
    write(p, "DECEMBER", 0, -0.004, 0.0135, ink("#7a2a24"), y - 0.0008, 0.13, middle=True)
    dx, dz, top = (w - 0.03) / 7, 0.0275, -0.017
    line = ink("#6a675e")
    for i in range(8):
        quad(p, -w / 2 + 0.015 + dx * i - 0.0004, top - 5 * dz, -w / 2 + 0.015 + dx * i + 0.0004, top, "paper", line, y - 0.0006)
    for j in range(6):
        quad(p, -w / 2 + 0.015, top - j * dz - 0.0004, w / 2 - 0.015, top - j * dz + 0.0004, "paper", line, y - 0.0011)
    for day in range(1, 32):  # the first was a Sunday
        j, i = divmod(day - 1, 7)
        write(p, str(day), -w / 2 + 0.015 + dx * i + 0.003, top - dz * j - 0.0105, 0.0078, ink("#8a2a24" if i == 0 or day == 25 else "#2a2824"), y - 0.0017, 0.12)
    j, i = divmod(23, 7)
    c = (-w / 2 + 0.015 + dx * (i + 0.42), top - dz * (j + 0.42))
    t = np.linspace(0.4, 0.4 + 2 * math.pi * 1.1, 16)
    o = np.c_[c[0] + 0.0175 * (1 + 0.02 * t) * np.cos(t), np.full(16, y - 0.0026), c[1] + 0.0125 * (1 + 0.02 * t) * np.sin(t)]
    rod(p, o, 0.0011, "paper", 3, ink("#b02820"), caps=False)
    with at(p, (0, -0.001, h / 2 - 0.006), pitch=90):
        turned(p, [(0.004, 0), (0.003, 0.005), (0.0004, 0.006)], "chrome", 7, tint=GILT)


def strip(p: Mesh, path: Sequence[Sequence[float]], wide: float, side: Sequence[float], mat: str, tint: Tint) -> None:
    """A tape along path, as wide as `wide` toward side; seen from before and behind."""
    q, w = np.asarray(path, float), np.asarray(side, float) * wide / 2
    n = len(q)
    v = np.vstack([q - w, q + w])
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    p.add(v, [*f, *(k[::-1] for k in f)], mat, tint, smooth=True)


def apron(p: Mesh) -> None:
    """Calico, hung by its neck tape on a hook that is screwed to the door: the bib sags between its corners, the skirt falls in folds of its own, the strings hang as she untied them."""
    print_ = (0.40, 0.455, 0.50, 0)
    red = srgb("#8a4a42", "cloth_plain")
    with at(p, pitch=90):  # the hook's plate, two screws
        turned(p, [(0.019, 0), (0.018, 0.003), (0.0004, 0.004)], "chrome", 10, tint=dim(CHROME, 0.9))
    rod(p, bend([(0, -0.002, 0.004), (0, -0.026, 0.0), (0, -0.045, 0.006), (0, -0.05, 0.026)], 2), 0.0048, "chrome", 7, CHROME)
    nu, nv = 20, 22
    long, bib = 0.86, 0.27
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    down = (1 - v) * long
    cut = np.interp(down, (0, bib - 0.03, bib + 0.04, long), (0.25, 0.33, 0.60, 0.70))  # how wide the cloth is, laid flat
    hangs = np.interp(down, (0, bib, bib + 0.12, long), (0.175, 0.24, 0.30, 0.36))  # and how wide it hangs
    a = u * 2 - 1
    fold = 0.024 * np.sin(u * 7.3 * math.pi + 0.7) * np.interp(down, (0, bib, bib + 0.15, long), (0, 0.25, 1, 1))
    start = np.stack([a * hangs / 2, -0.034 - 0.018 * (1 - a**2) - fold, -down], -1)
    rest = np.stack([(u - 0.5) * cut, -down], -1)
    pins = np.zeros(u.shape, bool)
    pins[-1, :2] = pins[-1, -2:] = True
    top = -0.135
    with at(p, (0, 0, top)):
        x = fall(start, rest, pins, wall=-0.004, seconds=1.7, stiff=0.10, rounds=12, seed=6)
        dyed(p, x, rest, "wallpaper_small", lambda i, j: red if j == 0 else print_, 0.003)
        for edge in (x[-1], x[:, 0], x[:, -1]):  # bound in red
            rod(p, edge[::1 if len(edge) == nu + 1 else 2] - (0, 0.002, 0), 0.0032, "cloth_plain", 4, red, caps=False)
        j0, i0 = np.meshgrid(np.arange(10, 15), np.arange(11, 17), indexing="ij")  # a pocket, sewn on where the cloth hangs
        q = x[j0, i0] - (0, 0.006, 0)
        cloth(p, q, rest[j0, i0] + 0.07, "wallpaper_small", dim(print_, 1.1), 0.001, False)
        rod(p, q[-1] - (0, 0.0015, 0), 0.0034, "cloth_plain", 4, red, caps=False)
        for i in (1, nu - 1):  # the neck tape, from its corners up over the hook
            c = x[-1, i]
            s = -1 if i == 1 else 1
            strip(p, bend([c + (0, -0.002, -0.012), c + (s * -0.006, 0.0, 0.045), (s * 0.028, -0.036, 0.108), (s * 0.009, -0.034, 0.138), (0, -0.034, 0.1435)], 2), 0.014, (1, 0, 0), "cloth_plain", red)
        for i, more in ((0, 0.42), (nu, 0.33)):  # strings
            c = x[round((1 - (bib + 0.03) / long) * nv), i]
            s = -1 if i == 0 else 1
            strip(p, bend([c, c + (s * 0.014, -0.012, -0.02), c + (s * 0.02, -0.014, -0.12), c + (s * 0.012, -0.008, -more)], 3), 0.016, (0.94, -0.34 * s, 0), "cloth_plain", red)


def broom(p: Mesh) -> None:
    """In the gap that the refrigerator's door needs: corn, sewn in four rows, leaning in the corner on its worn side; a dustpan hung on its handle."""
    straw = srgb("#a88444", "wood_raw")
    with at(p, (0, 0, 0.008), pitch=5.2, roll=0.6):
        n = 9
        t = np.linspace(-1, 1, n)
        rows = []
        for z, w, d in ((0.004, 0.066, 0.016), (0.09, 0.063, 0.021), (0.2, 0.052, 0.024), (0.27, 0.034, 0.025), (0.315, 0.017, 0.017)):
            y = d * np.sqrt(np.clip(1 - np.abs(t) ** 2.4, 0.02, 1))
            zz = z + (0.012 * t + 0.004 * np.sin(t * 19) if z < 0.01 else 0)
            rows.append(np.vstack([np.c_[-y, t * w, np.full(n, 0) + zz], np.c_[y[::-1], t[::-1] * w, np.full(n, 0) + np.asarray(zz + np.zeros(n))[::-1]]]))
        loops(p, [r[::-1] for r in rows], "wood_raw", [dim(straw, k) for k in (0.7, 1.0, 1.1, 1.0, 0.8)])
        for z in (0.17, 0.195, 0.22):
            w = float(np.interp(z, (0.09, 0.2, 0.27), (0.063, 0.052, 0.034)))
            rod(p, [(0.0225 * math.sqrt(max(0.05, 1 - abs(q) ** 2.4)), q * w, z) for q in np.linspace(-1, 1, 7)], 0.0016, "cloth_plain", 3, srgb("#8c2620", "cloth_plain"), caps=False)
        turned(p, [(0.0185, 0.30), (0.0175, 0.35), (0.0135, 0.362)], "metal", 9, tint=(0.34, 0.33, 0.31, 0))
        rod(p, [(0, 0, 0.33), (0, 0, 0.9), (0, 0, 1.33)], [0.0122, 0.0125, 0.0115], "oak", 8, (0.55, 0.45, 0.34, 0))
        turned(p, [(0.0122, 1.20), (0.0128, 1.22), (0.0122, 1.33), (0.0004, 1.338)], "paint", 8, tint=srgb("#8c2620"))


def potholder(p: Mesh, dyes: Sequence[str]) -> None:
    """Crocheted in rounds that turned out square, on a loop at the origin."""
    rod(p, bend([(0, -0.006, -0.03), (-0.008, -0.01, -0.01), (0, -0.012, 0.002), (0.008, -0.01, -0.01), (0, -0.006, -0.03)], 2), 0.0018, "wool", 4, srgb(dyes[0], "wool"), caps=False)
    with at(p, (0, -0.006, -0.112), roll=45 + 3):
        rings = [(0.06, 0.013, 0.0), (0.06, 0.013, -0.006), (0.046, 0.01, -0.008), (0.028, 0.008, -0.0085), (0.012, 0.004, -0.009)]
        q = [upright(oblong(-s, -s, s, s, r, 2), y) for s, r, y in rings]
        for i in range(len(q) - 1):
            loops(p, q[i : i + 2], "wool", srgb(dyes[max(0, i - 1) % len(dyes)], "wool"), cap=i == len(q) - 2)


def rug(p: Mesh, rx: float, ry: float, dyes: Sequence[str]) -> None:
    """A braid of old stockings and coats sewn round and round."""
    n, k = 22, len(dyes)
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda q, z: np.c_[(rx - ry + ry * q) * np.cos(t), ry * q * np.sin(t), np.full(n, z)]
    for i in range(k):
        a, b = 1 - i / k, 1 - (i + 1) / k
        t0 = srgb(dyes[i], "wool")
        rows = [ring(a, 0.0015 if i == 0 else 0.005), ring((a + b) / 2, 0.0098), ring(max(b, 0.004), 0.005)]
        loops(p, rows, "wool", [dim(t0, 0.6), dim(t0, 1.05), dim(t0, 0.6)], cap=i == k - 1)


def cat_corner(p: Mesh) -> None:
    """Under the milk door, where the radiator warms the floor: a dish that is full, a bowl of water. Nobody has come to eat."""
    with at(p, (1.18, 6.915, 0), 4):
        soft(p, (-0.2, -0.13, 0.0), (0.2, 0.13, 0.005), 0.004, "rubber", srgb("#5c6e62", "rubber"), 2)
        for x, full in ((-0.095, True), (0.095, False)):
            with at(p, (x, 0, 0.0052)):
                t = srgb("#c4bca4" if full else "#7f9c84", "enamel")
                turned(p, [(0.072, 0), (0.075, 0.004), (0.066, 0.034), (0.06, 0.036), (0.054, 0.012), (0.0005, 0.01)], "enamel", 15, tint=t)
                if full:
                    turned(p, [(0.055, 0.014), (0.05, 0.026), (0.035, 0.034), (0.0005, 0.038)], "wool", 13, tint=srgb("#6a4228", "wool"))
                    for k in range(8):
                        q = k * 2.4
                        r = 0.014 * math.sqrt(k)
                        with at(p, (r * math.cos(q), r * math.sin(q), 0.036 - r * 0.25), 77 * k, pitch=15 * (k % 3)):
                            p.box((-0.006, -0.005, -0.002), (0.006, 0.005, 0.007), "wool", dim(srgb("#7a4a2c", "wool"), 0.8 + 0.12 * (k % 4)), skip="b")
                else:
                    disc(p, (0, 0, 0.026), 0.0585, "ice", (0.62, 0.66, 0.66, 0), 16)


def gloves(p: Mesh) -> None:
    """Drying on the radiator: she has been out in the snow, some time today."""
    t = srgb("#6a3a44", "wool")
    for k, (x, yaw) in enumerate(((-0.095, 8), (0.055, -14))):
        with at(p, (x, -0.125, 0.664), yaw):
            s = 1 if k else -1
            soft(p, (-0.042, -0.055, 0), (0.042, 0.045, 0.02), 0.014, "wool", t, 2)
            for i in range(4):
                with at(p, (-0.0315 + 0.021 * i, -0.05, 0.01), pitch=10 + 6 * (i % 2)):
                    rod(p, [(0, 0, 0), (0.001 * (i - 1.5), -0.04, 0), (0.002 * (i - 1.5), -0.066 - 0.008 * (i in (1, 2)), 0)], [0.0098, 0.0095, 0.006], "wool", 5, t)
            rod(p, [(s * 0.036, 0.0, 0.01), (s * 0.055, -0.025, 0.008), (s * 0.06, -0.05, 0.002)], [0.011, 0.0105, 0.007], "wool", 5, t)
            soft(p, (-0.037, 0.035, -0.001), (0.037, 0.095, 0.017), 0.01, "wool", dim(t, 0.8), 2)


def on_the_walls(a: Asset) -> None:
    p = a.near
    with on(p, "S", 0.60, LEAF, 1.70):
        apron(p)
    with on(p, "W", WEST, 5.98, 1.55, 0.6):
        calendar(p)
    with at(p, (-2.872, 5.13, 0)):
        broom(p)
    cable(p, [(-2.792, 5.02, 0.16), (-2.83, 5.05, 0.03), (-2.875, 5.2, 0.005), (-2.90, 5.32, 0.01), (-2.917, 5.36, 0.07)], 0.0032, srgb("#4a3626", "plastic"))  # the refrigerator's flex
    with on(p, "N", STOVE - 0.03, Y1, 1.86):
        clock_face(p, 0.115, 11, 52, ("plastic", srgb("#b8ae92", "plastic")), deep=0.03, n=22)
        cable(p, [(0.03, -0.004, -0.12), (0.035, -0.006, -0.3), (0.02, -0.024, -0.5), (0.02, -0.03, -0.63)], 0.0028, srgb("#b8ae92", "plastic"))
    with on(p, "N", -0.40, Y1, 1.62):
        for x, dz, dyes in ((-0.055, 0.0, ("#c8b890", "#8a4a42", "#c8b890", "#5c7460")), (0.06, -0.03, ("#5c7460", "#c8b890", "#8a4a42", "#c8b890"))):
            with at(p, (x, 0.0, dz)):
                rod(p, [(0, 0, 0.004), (0, -0.014, 0.0), (0, -0.018, 0.012)], 0.0025, "chrome", 5, CHROME)
                potholder(p, dyes)
    with on(p, "E", 1.80, 6.62):
        gloves(p)
    with on(p, "E", 1.80, 6.62, 1.55, 0.8):
        framed(p, "prints", "crayon_house", 0.34, None, "oak", (0.5, 0.42, 0.34, 0), 0.018)
    with at(p, (-2.2, 6.10, 0), -3):
        rug(p, 0.52, 0.31, ("#5c3434", "#8a7a5c", "#3c5044", "#a8987c", "#5c3434"))


def kitchen(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    under_the_window(a)
    range_(a)
    fridge(a)
    across(a)
    table(a)
    on_the_walls(a)
    cat_corner(p)
    woven(p, first)
