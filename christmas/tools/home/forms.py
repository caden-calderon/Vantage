"""Shapes the hand knows, and cloth: what the rooms of `ladder` are put together from beside kit.py's boxes and tubes. World axes of the frame that is current, metres."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from drape import fall, shapes, throw
from drape import sheet as cloth
from kit import PLAIN, Mesh, Tint
from prints import material as printed_on
from prints import where
from things import patch


# --- Shapes that the hand knows
def mark(p: Mesh) -> tuple[int, int, int]:
    """Where the mesh stands now: for `age` and `bent`, which change what is added after it."""
    return len(p.faces), len(p.verts), p.count


def since(p: Mesh, start: tuple[int, int, int]) -> np.ndarray:
    """Corners added since, in the frame that is current now."""
    m = np.linalg.inv(p.frames[-1])
    return np.vstack(p.verts[start[1] :]) @ m[:3, :3].T + m[:3, 3]


def age(p: Mesh, start: tuple[int, int, int], fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> None:
    """Wear, yellowing, grease. fn(x, y, z) says for each corner what its tint is multiplied by: (n,) or (n, 3)."""
    k = np.asarray(fn(*since(p, start).T), float)
    k = np.repeat(k[:, None], 3, 1) if k.ndim == 1 else k
    for i in range(start[0], len(p.faces)):
        t = np.array(p.tints[i], float)
        t[:, :3] = np.clip(t[:, :3] * k[np.asarray(p.faces[i]) - start[2]], 0, 1)
        p.tints[i] = t


def bent(p: Mesh, start: tuple[int, int, int], fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> None:
    """Moves everything added since by fn(x, z) toward the viewer: what is written on a sheet goes with it when its corner curls."""
    way = p.frames[-1][:3, :3] @ np.array([0.0, -1, 0])
    q, n = since(p, start), 0
    for i in range(start[1], len(p.verts)):
        m = len(p.verts[i])
        p.verts[i] = p.verts[i] + np.outer(fn(q[n : n + m, 0], q[n : n + m, 2]), way)
        n += m


def soft(p: Mesh, lo: Sequence[float], hi: Sequence[float], r: float, mat: str, tint: Tint = PLAIN, skip: str = "", fine: dict[str, tuple[int, int]] | None = None, once: bool = False) -> None:
    """Sheet metal: its faces stay flat, and every edge between two of them is rolled over in two steps, so that it carries a line of light (in one if it is small, or told to). skip as in Mesh.box; fine: cells of a face, where it is to be worn."""
    if r < 0.0025:
        p.box(lo, hi, mat, tint, skip)
        return
    a, b, one = np.asarray(lo, float), np.asarray(hi, float), once or r < 0.005
    r = min(r, (b - a).min() * 0.49)
    letters = ("lr", "fk", "bt")
    for ax in range(3):  # toward a face that is left out nothing is rolled
        if letters[ax][0] in skip:
            a[ax] -= r
        if letters[ax][1] in skip:
            b[ax] += r
    mid, half = (a + b) / 2, (b - a) / 2
    there = lambda ax, s: letters[ax][s] not in skip
    v: list[np.ndarray] = []
    new: dict[tuple, int] = {}

    def corner(s: tuple[int, ...], *axes: int) -> int:
        key = (*s, *sorted(axes))
        if key not in new:
            sign = np.array(s) * 2 - 1
            d = np.zeros(3)
            d[list(axes)] = 1 / math.sqrt(len(axes))
            new[key] = len(v)
            v.append(sign * (half - r + r * d))
        return new[key]

    faces: list[list[int]] = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):  # the edges that run along ax
            if there(u, i) and there(w, j):
                ends = []
                for e in (0, 1):
                    s = [0, 0, 0]
                    s[ax], s[u], s[w] = e, i, j
                    ends.append((corner(tuple(s), u), corner(tuple(s), u, w), corner(tuple(s), w)))
                (p0, m0, q0), (p1, m1, q1) = ends
                faces += [[p0, p1, q1, q0]] if one else [[p0, p1, m1, m0], [m0, m1, q1, q0]]
    for s in np.ndindex(2, 2, 2):
        if all(there(ax, s[ax]) for ax in range(3)):
            x, y, z = (corner(s, k) for k in range(3))
            xy, yz, zx = corner(s, 0, 1), corner(s, 1, 2), corner(s, 0, 2)
            faces += [[x, y, z]] if one else [[x, xy, zx], [y, yz, xy], [z, zx, yz], [xy, yz, zx]]
    q = np.array(v) if v else np.zeros((0, 3))
    faces = [f if np.cross(q[f[1]] - q[f[0]], q[f[2]] - q[f[0]]) @ q[f].mean(0) > 0 else f[::-1] for f in faces]
    if faces:
        p.add(q + mid, faces, mat, tint, smooth=True)
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for side in (0, 1):
            if not there(ax, side):
                continue
            n, m = (fine or {}).get(letters[ax][side], (1, 1))
            if ax == 1:  # nu runs across, nv up
                n, m = m, n
            gu, gw = np.meshgrid(np.linspace(-1, 1, n + 1) * (half[u] - r), np.linspace(-1, 1, m + 1) * (half[w] - r))
            c = np.zeros((gu.size, 3))
            c[:, ax], c[:, u], c[:, w] = (side * 2 - 1) * half[ax], gu.ravel(), gw.ravel()
            f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)]
            p.add(c + mid, f if side else [k[::-1] for k in f], mat, tint)


def sweep(p: Mesh, path: Sequence[tuple[float, float]], prof: Sequence[tuple[float, float]], mat: str, tint: Tint = PLAIN, shut: bool = False) -> None:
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


def loops(p: Mesh, rings: Sequence[np.ndarray], mat: str, tint: Tint | Sequence[Tint] = PLAIN, smooth: bool = True, cap: bool = False, first: bool = False, round_: bool = False) -> None:
    """A skin over rings of equally many corners, each counterclockwise as seen from where the last one lies. tint: one, or one for each ring. cap closes the last one, first the first.
    round_: its stuff is laid round it in one piece (a seam at the first corner), and not flat on each face."""
    n = len(rings[0])
    v = np.vstack(rings)
    t = np.repeat(np.asarray(tint, float), n, 0) if np.ndim(tint) == 2 else tint
    f: list[Sequence[int]] = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 1) for i in range(n)]
    if cap:
        f.append(range((len(rings) - 1) * n, len(rings) * n))
    if first:
        f.append(range(n)[::-1])
    uv = None
    if round_:
        big = max(rings, key=lambda q: np.ptp(q, 0).sum())
        around = np.r_[0, np.cumsum(np.linalg.norm(np.diff(big, axis=0), axis=1))]
        run = np.r_[0, np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in pairwise(rings)])]
        uv = np.stack(np.meshgrid(around, run), -1).reshape(-1, 2)
    p.add(v, f, mat, t, uv, smooth)


def oblong(x0: float, y0: float, x1: float, y1: float, r: float | Sequence[float], n: int = 3) -> np.ndarray:
    """A rectangle with round corners, counterclockwise from its lower right one, 4 (n + 1) corners. r: one, or for lower right, upper right, upper left, lower left."""
    rs = [r] * 4 if np.ndim(r) == 0 else list(r)
    out = []
    for k, (cx, cy, sx, sy) in enumerate(((x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1), (x0, y0, 1, 1))):
        for t in np.linspace(-math.pi / 2, 0, n + 1) + k * math.pi / 2:
            out.append((cx + rs[k] * (sx + math.cos(t)), cy + rs[k] * (sy + math.sin(t))))
    return np.array(out)


def raise_(ring: np.ndarray, z: float) -> np.ndarray:
    return np.c_[ring, np.full(len(ring), z)]


def bend(points: Sequence[Sequence[float]], fine: int = 4) -> np.ndarray:
    """An easy curve through the points (Catmull and Rom)."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)


# --- Cloth
def chords(q: np.ndarray, off: float, must: set[int], most: int = 5) -> np.ndarray:
    """drape.rounder's way for one axis (the first) of a sheet whose cells have colours: curves through its rows, and of these only so many points as keep each flat within `off` metres of them, but every row in `must`, where one colour ends and the next begins."""
    n = len(q)
    if n < 3:
        return q
    s = np.linspace(0, n - 1, (n - 1) * most + 1)
    e = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
    i = np.minimum(s.astype(int), n - 2)
    f = (s - i).reshape(-1, 1, 1)
    a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
    fine = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    fine[..., 3:] = b[..., 3:] * (1 - f) + c[..., 3:] * f
    stops = sorted({k * most for k in must if 0 < k < n - 1} | {len(fine) - 1})
    keep, at_ = [0], 0
    for stop in stops:
        while at_ < stop:
            to = at_ + 1
            while to < stop:
                one, way, mid = fine[at_, :, :3], fine[to + 1, :, :3] - fine[at_, :, :3], fine[at_ + 1 : to + 1, :, :3]
                way = way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
                away = mid - one
                away = np.linalg.norm(away - (away * way).sum(-1, keepdims=True) * way, axis=-1)
                if np.percentile(away.max(0), 92) > off:
                    break
                to += 1
            keep.append(to)
            at_ = to
    return fine[keep]


def rounded_cells(x: np.ndarray, rest: np.ndarray, hues: Sequence[Callable[[int, int], Tint] | None], off: float = 0.0011, sewn: int = 0) -> tuple[np.ndarray, np.ndarray, list[Callable[[int, int], Tint] | None]]:
    """drape.rounder for a sheet that is coloured by cells: hues(i, j) for the old grid come back for the new one, and where two of them meet the sheet keeps its line, as it does along every `sewn` cells."""
    nv, nu = x.shape[:2]
    rows, cols = np.meshgrid(np.arange(nv, dtype=float), np.arange(nu, dtype=float), indexing="ij")
    must: list[set[int]] = [set(range(0, nv, sewn)) if sewn else set(), set(range(0, nu, sewn)) if sewn else set()]
    for of in hues:
        if of:
            dye = np.array([[of(i, j)[:3] for i in range(nu - 1)] for j in range(nv - 1)])
            must[0] |= {int(k) + 1 for k in np.flatnonzero((np.abs(np.diff(dye, axis=0)) > 1e-6).any((1, 2)))}
            must[1] |= {int(k) + 1 for k in np.flatnonzero((np.abs(np.diff(dye, axis=1)) > 1e-6).any((0, 2)))}
    q = np.concatenate([x, rest, rows[..., None], cols[..., None]], -1)
    q = chords(np.swapaxes(chords(np.swapaxes(q, 0, 1), off, must[1]), 0, 1), off, must[0])
    of_row, of_col = q[:, 0, -2] + 1e-6, q[0, :, -1] + 1e-6
    return q[..., :3], q[..., 3:-2], [((lambda i, j, was=was: was(int(of_col[i]), int(of_row[j]))) if was else None) for was in hues]


def dyed(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, hue: Callable[[int, int], Tint], rear: Tint | None = None, off: float = 0.0011) -> None:
    """drape.patched for half the triangles: a colour for each cell in front, and behind, if anybody can stand there, one colour in cells twice as tall."""
    x, rest, (hue,) = rounded_cells(x, rest, (hue,), off)
    nv, nu = x.shape[:2]
    q = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    patch(p, x.reshape(-1, 3), q, mat, [hue(k % (nu - 1), k // (nu - 1)) for k in range(len(q))], True, rest.reshape(-1, 2))
    if rear is not None:
        across, up = [*range(nu)], sorted({*range(0, nv, 2), nv - 1})
        b, r = x[np.ix_(up, across)], rest[np.ix_(up, across)]
        n, m = len(across), len(up)
        a_, b_ = np.gradient(b, axis=1), np.gradient(b, axis=0)
        way = np.cross(a_, b_)
        way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
        p.add((b - way * 0.004).reshape(-1, 3), [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(m - 1) for i in range(n - 1)], mat, rear, r.reshape(-1, 2), True)


def let_fall(p: Mesh, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, hue: Callable[[int, int], Tint], *, onto: range | None = None, pins: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, thick: float = 0.005,
             slack: float = 1.0, rear: Tint | None = None, **how: Any) -> np.ndarray:
    """drape.throw for what lies or hangs where nobody sees its other side."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[nv // 2], axis=0), axis=1))]
    down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, nu // 2], axis=0), axis=1))]
    rest = np.stack(np.meshgrid(along * slack, down * slack), -1)
    x = fall(q, rest, np.zeros(u.shape, bool) if pins is None else pins(u, v), onto=shapes(p, onto) if onto is not None else None, thick=thick, **how)
    dyed(p, x, rest, mat, hue, rear)
    return x


def hung(p: Mesh, half: Sequence[tuple[float, float]], long: float, mat: str, tint: Tint | Callable, *, full: float = 1.25, nu: int = 13, nv: int = 14, deep: float = 0.06, off: float = 0.02, held: float = 0.02, seed: int = 0, stiff: float = 0.12,
         thick: float = 0.004, hue: Callable[[int, int], Tint] | None = None, back: bool = True, folds: float = 2.5) -> np.ndarray:
    """A garment let go from a hook or a hanger against a wall at y 0, its top at z 0. half: (how far up, 0 to 1; half its width there); full: how much more cloth there is than that; held: the upper part, in metres, that does not fall."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    w = np.interp(v, *np.array(sorted(half)).T)
    a = u * 2 - 1
    q = np.stack([a * w, -(off + deep * np.sqrt(np.clip(1 - a**2, 0, 1)) * np.interp(v, (0, 0.8, 1), (1, 1, 0.5))) - 0.016 * np.sin(u * folds * 2 * math.pi + seed) * (1.1 - v), -long * (1 - v)], -1)
    rest = np.stack([a * w * full, v * long], -1)
    x = fall(q, rest, v > 1 - held / long, wall=-0.002, seconds=1.5, stiff=stiff, rounds=12, seed=seed)
    if hue:
        dyed(p, x, rest, mat, hue, tint if back else None)
    else:
        cloth(p, x, rest, mat, tint, thick, back)
    return x


def cling(p: Mesh, start: tuple[int, int, int], x: np.ndarray, off: float) -> None:
    """Lays what was added since, flat at y 0, onto a hanging cloth x."""
    q = x.reshape(-1, 3)

    def out(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = np.hypot(q[:, 0][:, None] - a, q[:, 2][:, None] - b)
        near = np.argsort(d, 0)[:4]
        w = 1 / np.maximum(np.take_along_axis(d, near, 0), 1e-4) ** 2
        return off - (q[near, 1] * w).sum(0) / w.sum(0)

    bent(p, start, out)


def thrown(p: Mesh, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, hue: Callable[[int, int], Tint], edge: Tint, back: bool = False, **how: Any) -> np.ndarray:
    """drape.throw in cells of colour, its cut edge in the colour `edge`: there it is left grey. back: whether its other side is seen anywhere; it is not where it lies."""
    first = len(p.faces)
    x = throw(p, start, nu, nv, mat, hue=hue, **how)
    for i in range(first + 2 * nu * nv, len(p.faces)):
        p.tints[i] = np.tile(np.asarray(edge, float), (len(p.tints[i]), 1))
    if not back:
        for q in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
            del q[first + nu * nv : first + 2 * nu * nv]
    return x


# --- Shoes: one last, and what is made over it
def easy(table: Sequence[tuple[float, float]], t: np.ndarray | float) -> np.ndarray:
    """A smooth line through (where, how much), read at t. It never goes past its points: between two it is level where it turns."""
    x, y = np.asarray(table, float).T
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    m[1:-1] = np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / np.where(d[1:] + d[:-1] == 0, 1, d[1:] + d[:-1]), 0)
    m[[0, -1]] = d[[0, -1]]
    q = np.clip(np.asarray(t, float), x[0], x[-1])
    i = np.clip(np.searchsorted(x, q, "right") - 1, 0, len(h) - 1)
    f = (q - x[i]) / h[i]
    return y[i] * (1 + 2 * f) * (1 - f) ** 2 + m[i] * h[i] * f * (1 - f) ** 2 + y[i + 1] * f**2 * (3 - 2 * f) + m[i + 1] * h[i] * f**2 * (f - 1)


LASTS: dict[str, dict[str, Any]] = {
    # All along the foot from 0, the back of the heel, to 1, the toe. half: half its width; high: how high the skin would arch if it closed; cut: up to what angle of that arch it goes (90: it is shut there); sole: its thickness,
    # lift: how far its underside is off the floor; px, pz: how square the arch is; toe: where it begins to round off. All in metres for a shoe 0.25 long.
    "nurse": {"half": ((0, 0.031), (0.15, 0.0325), (0.38, 0.0325), (0.55, 0.038), (0.70, 0.0435), (0.82, 0.042), (1, 0.036)), "high": ((0, 0.080), (0.2, 0.078), (0.36, 0.079), (0.48, 0.072), (0.62, 0.060), (0.75, 0.050), (0.88, 0.045), (1, 0.043)),
              "cut": ((0, 42), (0.1, 41), (0.24, 38), (0.34, 46), (0.41, 66), (0.46, 77), (0.60, 80), (0.655, 82), (0.668, 90), (1, 90)), "sole": ((0, 0.030), (0.3, 0.026), (0.6, 0.016), (0.8, 0.0135), (1, 0.013)), "lift": ((0, 0.001), (0.15, 0), (0.75, 0), (1, 0.007)),
              "px": 0.85, "pz": 0.62, "toe": 0.74, "welt": 0.0032, "rim": 0.0042},
    "loafer": {"half": ((0, 0.030), (0.15, 0.032), (0.38, 0.031), (0.55, 0.037), (0.70, 0.0415), (0.82, 0.039), (1, 0.032)), "high": ((0, 0.088), (0.2, 0.082), (0.36, 0.074), (0.48, 0.064), (0.62, 0.053), (0.75, 0.043), (0.88, 0.037), (1, 0.035)),
               "cut": ((0, 40), (0.1, 38), (0.24, 34), (0.38, 38), (0.46, 48), (0.505, 59), (0.525, 71), (0.532, 90), (1, 90)), "sole": ((0, 0.006), (1, 0.006)), "lift": ((0, 0.018), (0.25, 0.0165), (0.45, 0.008), (0.66, 0.0), (0.8, 0), (1, 0.008)),
               "px": 0.85, "pz": 0.62, "toe": 0.72, "welt": 0.0028, "rim": 0.0016, "block": 0.27},
    "pump": {"half": ((0, 0.026), (0.15, 0.028), (0.38, 0.026), (0.55, 0.033), (0.70, 0.0385), (0.82, 0.034), (1, 0.022)), "high": ((0, 0.082), (0.2, 0.074), (0.4, 0.062), (0.55, 0.052), (0.7, 0.041), (0.85, 0.033), (1, 0.028)),
             "cut": ((0, 39), (0.1, 36), (0.3, 24), (0.5, 25), (0.61, 33), (0.665, 47), (0.69, 65), (0.697, 90), (1, 90)), "sole": ((0, 0.0045), (1, 0.0045)), "lift": ((0, 0.062), (0.12, 0.060), (0.3, 0.046), (0.5, 0.021), (0.66, 0.003), (0.75, 0.0), (1, 0.005)),
             "px": 0.85, "pz": 0.6, "toe": 0.66, "welt": 0.0004, "rim": 0.0011, "heel": 0.0085},
    "slipper": {"half": ((0, 0.033), (0.15, 0.035), (0.38, 0.034), (0.55, 0.040), (0.70, 0.045), (0.82, 0.044), (1, 0.037)), "high": ((0, 0.07), (0.3, 0.07), (0.46, 0.064), (0.6, 0.056), (0.75, 0.046), (0.88, 0.040), (1, 0.038)),
                "cut": ((0, 0), (0.36, 0), (0.40, 6), (0.445, 38), (0.475, 60), (0.487, 74), (0.492, 90), (1, 90)), "sole": ((0, 0.013), (0.5, 0.012), (1, 0.011)), "lift": ((0, 0), (0.8, 0), (1, 0.004)),
                "px": 0.9, "pz": 0.66, "toe": 0.72, "welt": 0.0022, "rim": 0.0058},
    "skate": {"half": ((0, 0.033), (0.15, 0.035), (0.36, 0.0345), (0.55, 0.038), (0.70, 0.043), (0.82, 0.041), (1, 0.035)), "high": ((0, 0.185), (0.2, 0.185), (0.36, 0.176), (0.44, 0.146), (0.52, 0.104), (0.62, 0.073), (0.75, 0.056), (0.88, 0.05), (1, 0.047)),
              "cut": ((0, 58), (0.1, 57), (0.2, 54), (0.28, 57), (0.335, 74), (0.37, 79), (0.60, 80), (0.63, 82), (0.645, 90), (1, 90)), "sole": ((0, 0.0085), (1, 0.0085)), "lift": ((0, 0), (1, 0)),
              "px": 0.45, "pz": 0.7, "toe": 0.74, "welt": 0.002, "rim": 0.0055},
}


def spread(p: Mesh, v: np.ndarray, faces: Sequence[Sequence[int]], mat: str, tint: Tint | np.ndarray, smooth: bool = False) -> None:
    """Mesh.add for a small thing seen mostly from above: its stuff laid over it in one piece, without looking at each face."""
    q = np.asarray(v, float)
    p.add(q, faces, mat, tint, np.c_[q[:, 0] + 0.7 * q[:, 2] * np.sign(q[:, 0] - q[:, 0].mean()), q[:, 1] + 0.2 * q[:, 2]], smooth)


class Last:
    """The skin over a last of `long` metres, toe to -y, its sole's underside on z 0: `on(t, a, off)` is a place on it, t along the foot, a in degrees round it from 0 at the outer edge over 90 to 180 at the inner one, `off` metres out."""

    def __init__(self, kind: str, long: float, left: bool, wide: float = 1.0) -> None:
        self.k, self.long, self.s, self.f, self.wide = LASTS[kind], long, (-1 if left else 1), long / 0.25, wide

    def read(self, what: str, t: np.ndarray | float) -> np.ndarray:
        return easy(self.k[what], t) * (1 if what == "cut" else self.f * (self.wide if what == "half" else 1))

    def ends(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How the outline rounds off at both ends, in width and in height."""
        toe, heel = self.k["toe"], 0.135
        h, q = np.clip(1 - t / heel, 0, 1), np.clip((t - toe) / (1 - toe), 0, 1)
        return (1 - h**2.3) ** (1 / 2.3) * (1 - q**2.15) ** (1 / 2.15), (1 - q**3) ** 0.46

    def raw(self, t: np.ndarray, a: np.ndarray) -> np.ndarray:
        t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
        w, h = self.ends(t)
        c, s = np.cos(a), np.clip(np.sin(a), 0, 1)
        inner = c < 0  # the instep's side is hollow at the arch, the other swings out at the ball
        half = self.read("half", t) * w * np.where(inner, 1 - 0.10 * np.exp(-(((t - 0.42) / 0.13) ** 2)), 1 + 0.03 * np.exp(-(((t - 0.62) / 0.15) ** 2)))
        up = self.read("high", t) * h * s ** self.k["pz"]
        mid = easy(((0, 0.0), (0.35, -0.001), (0.65, 0.0005), (1, 0.0085)), t) * self.f
        x = -self.s * half * np.sign(c) * np.abs(c) ** self.k["px"] + self.s * mid
        heel = np.clip(1 - t / 0.135, 0, 1) * 0.0045 * self.f * np.sin(np.clip(up / (0.06 * self.f), 0, 1.25) * math.pi)
        return np.stack([x, (0.5 - t) * self.long + heel, self.read("lift", t) + self.read("sole", t) + up], -1)

    def on(self, t: np.ndarray | float, a: np.ndarray | float, off: float = 0.0) -> np.ndarray:
        q = self.raw(t, a)
        return q + self.out(t, a) * off if off else q

    def out(self, t: np.ndarray | float, a: np.ndarray | float) -> np.ndarray:
        """The way out of the skin at a place."""
        t, a = np.asarray(t, float), np.asarray(a, float)
        n = np.cross(self.raw(np.clip(t + 0.012, 0, 0.985), a) - self.raw(np.clip(t - 0.012, 0.012, 1), a), self.raw(t, np.clip(a + 4, 2, 178)) - self.raw(t, np.clip(a - 4, 2, 178))) * self.s
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        for tip, way in ((np.clip(1 - t / 0.018, 0, 1), (0, 1, 0.08)), (np.clip((t - 0.985) / 0.015, 0, 1), (0, -1, 0.25))):  # at its very ends it has no side to look to
            w = np.broadcast_to(tip, n.shape[:-1])[..., None]
            n = n * (1 - w) + np.array(way) * w
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def shoe(p: Mesh, kind: str, tint: Tint, left: bool, long: float = 0.25, *, sole: Tint | None = None, lining: Tint = (0.6, 0.55, 0.45, 0), mat: str = "trim", under: str = "", laces: Tint | None = None, eyes: int = 5, seams: Tint | None = None, fine: float = 1.0, wide: float = 1.0,
         loose: float = 1.0, holes: Tint | None = None, seed: int = 0) -> Last:
    """A shoe made over a last (LASTS), toe to -y, standing on z 0. laces: their colour; they go through `eyes` pairs of eyelets, crosswise, and their two ends lie loose; seams: the colour of the lines it is sewn along. fine: how many corners. Gives its last, for what is put on it."""
    q = Last(kind, long, left, wide)
    k, f, s = q.k, q.f, q.s
    cut_ = k["cut"]
    shut = next(t for (t, a), (_, b) in zip(cut_, cut_[1:] + ((1, 90),), strict=True) if a >= 90 and b >= 90)  # where the opening ends
    n = lambda m: max(3, round(m * fine))
    heel = 0.135 * (1 - np.cos(np.linspace(0, math.pi / 2, (6 if fine > 0.5 else 4) + 1)))
    toe = k["toe"] + (1 - k["toe"]) * np.sin(np.linspace(0, math.pi / 2, (8 if fine > 0.5 else 5) + 1))
    t = np.r_[heel, np.linspace(0.135, shut, n(9) + 1)[1:], np.linspace(shut, k["toe"], n(3) + 1)[1:], toe[1:]]
    j_shut, m = len(heel) + n(9) - 1, n(7)
    cut = np.where(np.arange(len(t)) >= j_shut, 90.0, np.minimum(q.read("cut", t), 88.5))
    # The skin, both halves in one so that it is smooth over the toe and round the heel: columns 0..m the outer side, up to its edge, and m+1..2m+1 the inner, down again
    u = np.linspace(0, 1, m + 1) ** 0.9
    left_, right_ = q.on(t[:, None], cut[:, None] * u), q.on(t[:, None], 180 - cut[:, None] * u[::-1])
    grid = np.concatenate([left_, right_], 1)
    wide_ = 2 * m + 2
    first = np.where(np.arange(len(t)) >= j_shut, m, m + 1)
    index = lambda j, i: j * wide_ + (first[j] if i == m + 1 else i)
    where = lambda j, i: index(0, 2 * m + 1 - i) if j == 0 and i > m else index(j, i)
    turn = lambda f_: f_ if s < 0 else f_[::-1]
    spread(p, grid.reshape(-1, 3), [turn((where(j, i), where(j, i + 1), where(j + 1, i + 1), where(j + 1, i))) for j in range(len(t) - 1) for i in range(2 * m + 1) if i != m], mat, tint, smooth=True)
    # Round its edge: rolled over, and down inside to where the foot stands
    way = np.vstack([left_[: j_shut + 1, -1][::-1], right_[1 : j_shut, 0]])
    ts, side = np.r_[t[: j_shut + 1][::-1], t[1:j_shut]], np.r_[np.zeros(j_shut + 1), np.ones(j_shut - 1)]
    aa = np.where(side == 0, q.read("cut", ts), 180 - q.read("cut", ts))
    aa[0] = 90
    out = q.out(ts, np.clip(aa, 3, 177))
    c = len(way)
    along = np.roll(way, -1, 0) - np.roll(way, 1, 0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    up = np.cross(along, out) * s
    up *= np.where((up[:, 2:3] < -0.2) & (ts[:, None] < shut - 0.05), -1, 1)
    r = k["rim"] * f
    mull = kind == "slipper"
    open_ = [i for i in range(c)] if not mull else [i for i in range(c) if q.read("cut", ts[i]) > 4 or i == 0]
    ring = [way + out * r * a + up * r * b for a, b in ((0.0, 0.0), (0.42, 0.45), (0.1, 1.15), (-0.75, 1.25), (-1.35, 0.55), (-1.5, -0.4))]
    floor = q.read("lift", ts) + q.read("sole", ts) + 0.003 * f
    for g in (0.45, 1.0):  # inside
        base = q.on(ts, np.where(side == 0, 14, 166)) - out * (0, 0, 0) - np.c_[out[:, :2], 0 * ts] * 0.0035 * f
        base[:, 2] = floor
        ring.append(ring[5] * (1 - g) + base * g)
    v, tone = np.vstack(ring), np.repeat(np.array([dim_(tint, 1.0), dim_(tint, 1.04), dim_(tint, 1.04), dim_(tint, 1.0), dim_(lining, 0.9), dim_(lining, 0.7), dim_(lining, 0.42), dim_(lining, 0.3)]), c, 0)
    pairs = [(i, (i + 1) % c) for i in range(c) if not mull or (i in open_ and (i + 1) % c in open_)]
    spread(p, v, [turn((g * c + a, g * c + b, (g + 1) * c + b, (g + 1) * c + a)) for g in range(len(ring) - 1) for a, b in pairs], mat, tone, smooth=True)
    # The sock it stands on
    inside = np.array([(j, e) for e in (0, 1) for j in range(len(t))])
    if mull:
        q0, q1 = q.on(t, np.full(len(t), 2.0)), q.on(t, np.full(len(t), 178.0))
        high = q.read("lift", t) + q.read("sole", t) + 0.0045 * f
        mid = (q0 + q1) / 2 + (0, 0, 0)
        rows = np.stack([np.c_[q0[:, :2], high - 0.003 * f], np.c_[(q0 * 0.86 + q1 * 0.14)[:, :2], high], np.c_[mid[:, :2], high - 0.0015 * f], np.c_[(q0 * 0.14 + q1 * 0.86)[:, :2], high], np.c_[q1[:, :2], high - 0.003 * f]], 1)
        spread(p, rows.reshape(-1, 3), [turn((j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i)) for j in range(len(t) - 1) if t[j] < shut + 0.02 for i in range(4)], mat, lining, smooth=True)
    else:
        base = ring[-1]
        spread(p, np.vstack([base, base.mean(0)[None]]), [turn((a, b, c)) for a, b in pairs], mat, dim_(lining, 0.4))
    del inside
    # The sole, a finger's breadth of it standing out all round
    edge = np.vstack([q.on(t, np.zeros(len(t))), q.on(t[1:-1], np.full(len(t) - 2, 180.0))[::-1]])[:, :2]
    te = np.r_[t, t[1:-1][::-1]]
    d = np.roll(edge, -1, 0) - np.roll(edge, 1, 0)
    nrm = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    nrm *= np.sign(((edge - edge.mean(0)) * nrm).sum())
    low, thick, w = q.read("lift", te), q.read("sole", te), k["welt"] * f
    dye = np.asarray(sole or dim_(tint, 0.8))
    stuff = under or mat
    prof = ((w * 0.1, 0.0, 0.62), (w * 0.75, 0.10, 0.8), (w * 0.82, 0.45, 0.95), (w * 0.8, -0.0040, 0.95), (w * 0.35, -0.0031, 0.5), (w, -0.0022, 1.04), (w * 0.9, 1.0, 1.1), (-0.002, 1.02, 0.7)) if fine >= 1 and w > 0.001 and thick.min() > 0.0075 * f else ((0.0, 0.0, 0.7), (w * 0.9, 0.2, 0.9), (w, 0.9, 1.0), (-0.002, 1.02, 0.8))
    walls_ = [np.c_[edge + nrm * o, low + (thick * z if z >= 0 else thick + z * f)] for o, z, _ in prof]
    e = len(edge)
    ccw = np.cross(np.r_[edge[1] - edge[0], 0], np.r_[edge[2] - edge[1], 0])[2] > 0
    spread(p, np.vstack(walls_), [f_ if ccw else f_[::-1] for g in range(len(prof) - 1) for i in range(e) for f_ in [(g * e + i, g * e + (i + 1) % e, (g + 1) * e + (i + 1) % e, (g + 1) * e + i)]], stuff, np.repeat(np.array([dim_(dye, z) for *_, z in prof]), e, 0), smooth=True)
    if q.read("lift", 0.5) > 0.01:  # seen from below, where it does not touch the ground
        spread(p, walls_[0], [range(e)[::-1] if ccw else range(e)], stuff, dim_(dye, 0.7))
    if "block" in k:
        o = np.array([i for i in range(len(edge)) if te[i] <= k["block"]])
        o = o[np.argsort(np.where(o < len(t), o, o - len(edge)))]
        rows = [np.c_[edge[o] * g + edge[o].mean(0) * (1 - g) + nrm[o] * w * 0.7, z * low[o] + (z == 1) * 0.0012] for g, z in ((0.955, 0.0), (0.965, 0.12), (1.0, 1.0))]
        way_ = np.cross(np.r_[rows[0][1, :2] - rows[0][0, :2], 0], np.r_[rows[0][2, :2] - rows[0][1, :2], 0])[2] > 0
        loops(p, rows if way_ else [q_[::-1] for q_ in rows], stuff, [dim_(dye, 0.55), dim_(dye, 0.85), dye])
    if "heel" in k:  # and what holds it up behind
        g = np.arange(12) / 12 * 2 * math.pi
        y0, foot = 0.5 * long - 0.024 * f, k["heel"] * f
        zz = q.read("lift", 0.09)
        rows = [np.c_[foot * a * np.cos(g), y0 + b * f + foot * c * np.sin(g), np.full(12, z)] for a, b, c, z in ((0.95, 0.004, 0.9, 0.0), (1, 0.004, 1, 0.003), (1.0, 0.002, 1.0, zz * 0.3), (1.45, -0.001, 1.35, zz * 0.7), (2.3, -0.002, 2.1, zz - 0.0015))]
        loops(p, rows, stuff, [dim_(dye, 0.5), dim_(dye, 0.8), dye, dye, dye], first=True)
    if seams:
        run = lambda ta, off=0.0004: [tuple(v_) for v_ in q.on(np.array([a for a, _ in ta]), np.array([b for _, b in ta]), off)]
        for s_ in (0, 1):  # the quarters lie over the vamp: down from the end of the opening to the sole
            line = bend([(shut + 0.016, 90), (shut + 0.042, 62), (shut - 0.005, 34), (shut - 0.12, 9), (shut - 0.13, 1)], 4)
            p.tube(run([(a, 180 - b if s_ else b) for a, b in line]), 0.0009 * f, mat, 4, seams, caps=False)
            if laces and fine >= 1:  # the piece the eyelets are in
                line = bend([(shut + 0.004, 62), (shut - 0.09, 56), (cut_[4][0] + 0.02, 48), (cut_[3][0] + 0.02, 34)], 4)
                p.tube(run([(a, 180 - b if s_ else b) for a, b in line]), 0.0007 * f, mat, 3, seams, caps=False)
        a_ = np.array([q.read("cut", 0.0) * z for z in np.linspace(0.97, 0.03, 7)])
        p.tube([tuple(v_ + (0, 0.0006, 0)) for v_ in q.on(np.zeros(7), a_)], 0.0011 * f, mat, 4, seams, caps=False)
    if laces:
        tongue(p, q, shut, tint, lining, mat)
        lace(p, q, shut, eyes, laces, holes or (0.45, 0.45, 0.46, 0), loose, seed, mat, 5 if fine >= 1 else 4)
    if kind == "loafer":  # a strap over the instep, and the seam its toe is puckered into
        a_ = np.linspace(10, 170, 13)
        tt = lambda a: 0.60 - 0.035 * np.sin(np.radians(a))
        spread(p, np.vstack([q.on(tt(a_) + d_, a_, o) for d_, o in ((-0.038, 0.0002), (-0.034, 0.0017), (0.034, 0.0017), (0.038, 0.0002))]), [turn((g * 13 + i, (g + 1) * 13 + i, (g + 1) * 13 + i + 1, g * 13 + i + 1))[::-1] for g in range(3) for i in range(12)], mat, tint, smooth=True)
        line = np.array(bend([(0.63, 30), (0.76, 34), (0.86, 45), (0.895, 66), (0.90, 90), (0.895, 114), (0.86, 135), (0.76, 146), (0.63, 150)], 2))
        p.tube(q.on(line[:, 0], line[:, 1], 0.0006), 0.0013 * f, mat, 4, dim_(tint, 1.2), caps=False)
    return q


def dim_(t: Tint | np.ndarray, k: float) -> Tint:
    return (*(float(min(1.0, c * k)) for c in t[:3]), 0.0)


def tongue(p: Mesh, q: Last, shut: float, tint: Tint, lining: Tint, mat: str) -> None:
    """Under the laces, padded, up out of the opening and leaning a little forward."""
    ankle, f = q.k["cut"][4][0], q.f
    t = np.linspace(shut + 0.02, ankle - 0.05, 9)
    a = np.linspace(-1, 1, 7)
    way = q.on(t, np.full(9, 90.0), -0.0055 * f)
    d = np.gradient(way, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    beyond = way[-1] + np.array([d[-1] * 0.006 + (0, 0, 0.0015), d[-1] * 0.0105 + (0, 0, 0.005), d[-1] * 0.0135 + (0, 0, 0.0095)]) * f
    way = np.vstack([way, beyond])
    d = np.gradient(way, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.cross(d, (1.0, 0, 0))
    n *= np.sign(n[:, 2:3] + 1e-9)
    half = np.interp(np.arange(len(way)), (0, 8, 10, 11), (0.015, 0.0215, 0.020, 0.0155)) * f
    face = way[:, None] + a[None, :, None] * half[:, None, None] * np.array([1.0, 0, 0]) - (n * 0.0075 * f)[:, None] * (a**2)[None, :, None]
    fat = 0.0045 * f * np.interp(np.arange(len(way)), (0, 4, 10, 11), (0.3, 0.8, 1.0, 0.35))[:, None, None] * (1 - a[None, :, None] ** 4)
    front, back = face + n[:, None] * fat * 0.5, face - n[:, None] * fat * 0.7 - n[:, None] * 0.0006
    r, c = face.shape[:2]
    flip = np.cross((1.0, 0, 0), way[1] - way[0]) @ n[0] < 0
    cells_ = [(j * c + i, j * c + i + 1, (j + 1) * c + i + 1, (j + 1) * c + i) for j in range(r - 1) for i in range(c - 1)]
    v = np.vstack([front.reshape(-1, 3), back.reshape(-1, 3)])
    rim = [*range((r - 1) * c, r * c), *[j * c + c - 1 for j in range(r - 2, 4, -1)]]
    rim = [*[j * c for j in range(5, r - 1)], *rim]
    all_ = [g if not flip else g[::-1] for g in cells_] + [tuple(i + r * c for i in (g[::-1] if not flip else g)) for g in cells_]
    edge = [(x, y, y + r * c, x + r * c) for x, y in pairwise(rim)]
    spread(p, v, all_ + [g if not flip else g[::-1] for g in edge], mat, np.vstack([np.tile(dim_(tint, 0.98), (r * c, 1)), np.tile(dim_(lining, 0.85), (r * c, 1))]), smooth=True)


def lace(p: Mesh, q: Last, shut: float, eyes: int, tint: Tint, metal: Tint, loose: float, seed: int, mat: str, sides: int = 5) -> None:
    """Up out of one eyelet, over the gap and the tongue, under the other side and out of its next eyelet; what is left over lies where it fell, stiff at its tips."""
    f, ankle = q.f, q.k["cut"][4][0]
    ts = np.linspace(shut - 0.024, ankle + 0.004, eyes)
    cut = q.read("cut", ts)
    inset = np.degrees(0.0078 * f / np.maximum(q.read("high", ts), 1e-3)) * 1.05
    place = lambda i, e, off, back=0.0: q.on(ts[i], (cut[i] - inset[i] * (1 - back)) if e == 0 else 180 - (cut[i] - inset[i] * (1 - back)), off)
    r = 0.0017 * f
    for i in range(eyes):
        for e in (0, 1):
            t, a = ts[i], cut[i] - inset[i]
            n = q.out(t, a if e == 0 else 180 - a)
            u = np.cross(n, (0.0, 1, 0))
            u /= np.linalg.norm(u)
            w, c = np.cross(n, u), place(i, e, 0)
            m = 9 if sides > 4 else 7
            g = np.arange(m + 1) / m * 2 * math.pi
            rows = [c + n * h * f + (np.cos(g)[:, None] * u + np.sin(g)[:, None] * w) * rr * f for rr, h in ((0.0037, 0.0), (0.0029, 0.0011), (0.0019, 0.0002))]
            spread(p, np.vstack(rows), [(j * (m + 1) + k_, j * (m + 1) + k_ + 1, (j + 1) * (m + 1) + k_ + 1, (j + 1) * (m + 1) + k_) for j in range(2) for k_ in range(m)], "chrome", metal, smooth=True)
            spread(p, rows[-1][:-1], [range(m)], "rubber", (0.2, 0.2, 0.2, 0))
    over = lambda i, h: q.on(ts[i], 90.0, h * f)

    def bar(i: int, e: int, k: int, high: float) -> None:  # from eyelet i on side e to under the edge by eyelet k on the other
        c = (over(i, high) + over(k, high)) / 2
        line = [place(i, e, -0.0012 * f), place(i, e, 0.0018 * f, 0.08), place(i, e, 0.0024 * f, 0.6), c, c + (place(k, 1 - e, 0) - c) * 0.4, place(k, 1 - e, -0.0014 * f, 0.92), place(k, 1 - e, -0.0032 * f, 0.6)]
        p.tube(bend(line, 2 if sides > 4 else 1), r, mat, sides, tint, caps=False)
    line = [place(0, 0, -0.0012 * f), place(0, 0, 0.0018 * f, 0.05), place(0, 0, 0.0025 * f, 0.6), over(0, 0.0012), place(0, 1, 0.0025 * f, 0.6), place(0, 1, 0.0018 * f, 0.05), place(0, 1, -0.0012 * f)]
    p.tube(bend(line, 2 if sides > 4 else 1), r, mat, sides, tint, caps=False)
    for i in range(eyes - 1):
        bar(i, 0, i + 1, 0.0004)
        bar(i, 1, i + 1, 0.0040)
    rng = np.random.default_rng(seed + 5)
    if loose < 0:  # tied in a bow that has slipped down a little
        c = over(eyes - 1, 0.0062)
        t0 = ts[-1]
        for e in (0, 1):
            ang = lambda b, e=e: 90 - b if e == 0 else 90 + b
            top_ = place(eyes - 1, e, 0.0026 * f)
            p.tube(bend([place(eyes - 1, e, -0.001 * f), top_, (top_ + c) / 2, c], 2), r, mat, sides, tint, caps=False)
            wide_, far = 34 - 5 * e, 0.075 + 0.02 * e
            p.tube(bend([c, q.on(t0 + 0.022, ang(wide_ * 0.55), 0.0085 * f), q.on(t0 + far * 0.72, ang(wide_), 0.0075 * f), q.on(t0 + far, ang(wide_ * 0.86), 0.0035 * f), q.on(t0 + far * 0.8, ang(wide_ * 0.55), 0.0030 * f), q.on(t0 + 0.024, ang(7), 0.0050 * f), c], 2), r, mat, sides, tint, caps=False)
            p.tube(bend([c, q.on(t0 + 0.03, ang(4 + 9 * e), 0.0068 * f), q.on(t0 + 0.085, ang(9 + 8 * e), 0.0042 * f), q.on(t0 + 0.135 + 0.03 * e, ang(20 + 9 * e), 0.0032 * f)], 2), r, mat, sides, tint)
        p.lathe([(r * 0.8, -r * 1.3), (r * 1.9, -r * 0.7), (r * 1.9, r * 0.7), (r * 0.8, r * 1.3)], mat, 6, tuple(c), tint)
    for e in (0, 1) if loose > 0 else ():  # out at the top, down over the side, along the ground
        side = (-1 if e == 0 else 1) * q.s
        a = cut[-1] - inset[-1]
        ang = lambda b, e=e: b if e == 0 else 180 - b
        t0 = ts[-1]
        down = [place(eyes - 1, e, -0.001 * f), place(eyes - 1, e, 0.003 * f), q.on(t0 + 0.012, ang(a * 0.80), 0.0045 * f), q.on(t0 + 0.03, ang(a * 0.52), 0.003 * f), q.on(t0 + 0.035, ang(a * 0.22), 0.0026 * f)]
        # From the sole's edge it goes on along the ground, turning this way and that
        x, y, _ = down[-1]
        g, h = q.k["welt"] * f + 0.0035, float(q.read("sole", t0 + 0.035))
        way, here, turn_ = [(x + side * g, y - 0.003, h * 0.75), (x + side * (g + 0.004), y - 0.007, r + 0.003)], np.array([x + side * (g + 0.011), y - 0.016]), math.radians(-90 + side * 38)
        for k_ in range(round(9 * loose)):
            way.append((here[0], here[1], r + 0.0004))
            turn_ += -side * 0.42 * math.cos(k_ * 0.75 + float(rng.uniform(-0.5, 0.5)))
            here = here + 0.0135 * f * np.array([math.cos(turn_), math.sin(turn_)])
        line = bend([*down, *way], 2)
        line[:, 2] = np.maximum(line[:, 2], r + 0.0003)
        p.tube(line, r, mat, sides, tint, caps=False)
        tip = line[-1] - line[-2]
        tip /= np.linalg.norm(tip)
        p.tube([line[-1] - tip * 0.001, line[-1] + tip * 0.011 * f, line[-1] + tip * 0.0125 * f], [r * 0.8, r * 0.75, r * 0.3], "plastic", sides, (0.75, 0.75, 0.72, 0))


# --- What lies about
def flattened(p: Mesh, way: np.ndarray, side: np.ndarray, half: np.ndarray, fat: np.ndarray | float, mat: str, tint: Tint | np.ndarray, *, n: int = 12, creased: float = 0.35, seed: float = 0.0, shut: bool = True) -> np.ndarray:
    """An empty stocking, strap or sleeve in the air or over an edge: closed all round, along `way` (m, 3), `side` (3 or m, 3) the way it is broad, half its breadth and half its thickness there. creased: how far lengthwise folds stand up, against `fat`.
    tint: one, or one for each point of the way. Gives its corners (m, n, 3)."""
    way = np.asarray(way, float)
    m = len(way)
    d = np.gradient(way, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    u = np.broadcast_to(np.asarray(side, float), (m, 3))
    u = u - d * (u * d).sum(1, keepdims=True)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    w = np.cross(d, u)
    a = np.arange(n) / n * 2 * math.pi
    half, fat = np.broadcast_to(np.asarray(half, float), (m,)), np.broadcast_to(np.asarray(fat, float), (m,))
    c = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    fold = creased * (np.sin(c * 5.2 + seed + run[:, None] * 9) + 0.6 * np.sin(c * 9 - run[:, None] * 23 + seed * 2)) * (1 - c**4)
    v = way[:, None] + u[:, None] * (c[None] * half[:, None])[..., None] + w[:, None] * ((np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7)[None] * fat[:, None] + fold * fat[:, None])[..., None]
    t = np.asarray(tint, float)
    loops(p, list(v), mat, list(t) if t.ndim == 2 else tint, cap=shut, first=shut, round_=True)
    return v


def newspaper(p: Mesh, w: float, h: float, name: str = "newspaper", heavy: Sequence[tuple[float, float, float]] = (), curls: tuple[float, float, float, float] = (0.012, 0.004, 0.02, 0.007), seed: float = 0.0, tint: Tint = PLAIN, flip: bool = False, leaves: int = 2) -> Callable[[float, float], float]:
    """Lying face up, its foot to -y, middle at the origin: folded across the middle once and never quite flat again, its corners up, flat where something stands on it. heavy: x, y and how far round. curls: left low, right low, right high, left high.
    Gives how high it lies at a place."""
    def lift(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        a, b = x / w * 2, y / h * 2
        z = 0.0055 * np.exp(-np.abs(y) / 0.016) * (0.7 + 0.3 * np.sin(x * 17 + seed)) + 0.0022 * (1 + np.sin(x * 13 + y * 9 + seed)) * (np.abs(b) ** 2) + 0.0013 * (1 + np.sin(x * 31 - y * 14 + seed * 2))
        for (sx, sy), k in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), curls, strict=True):
            z = z + k * np.clip((sx * a + sy * b - 1.25) / 0.75, 0, 1) ** 1.7
        for hx, hy, r in heavy:
            q = np.clip((np.hypot(x - hx, y - hy) - r) / 0.05, 0, 1)
            z = z * q * q * (3 - 2 * q)
        return z + 0.0005 * leaves
    us, vs = np.array([-1, -0.86, -0.62, -0.3, 0, 0.3, 0.62, 0.86, 1]) * w / 2, np.array([-1, -0.88, -0.66, -0.4, -0.16, -0.06, 0, 0.06, 0.16, 0.4, 0.66, 0.88, 1]) * h / 2
    x, y = (q.ravel() for q in np.meshgrid(us, vs))
    n, m = len(us), len(vs)
    u0, v0, u1, v1 = where("wares", name, w, h, flip)
    each = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m - 1) for i in range(n - 1)]
    uv = np.c_[u0 + (u1 - u0) * (x / w + 0.5), v0 + (v1 - v0) * (y / h + 0.5)]
    top = np.c_[x, y, lift(x, y)]
    p.add(top, each, printed_on("wares", name), tint, uv, True)
    p.add(top - (0, 0, 0.0004), [f[::-1] for f in each if max(top[list(f), 2]) > 0.0045], "paper", (0.62, 0.6, 0.53, 0), smooth=True)
    grey: Tint = (0.55, 0.53, 0.47, 0)
    for k in range(leaves):  # the leaves in it, each slipped a little
        q = np.array([(sx * w / 2 + 0.0012 * math.sin(k * 3 + seed + sx), sy * h / 2 + 0.0016 * math.sin(k * 5 + seed + sy)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * (1 + 0.004 * (k + 1))
        p.add(np.c_[q, np.full(4, 0.0005 * (leaves - k) - 0.0003)], [range(4)], "paper", dim_(grey, 1 - 0.12 * k))
    return lambda a, b: float(lift(a, b))


def wad(p: Mesh, r: float, tint: Tint, seed: int = 0, mat: str = "paper", sides: int = 16, rings: int = 10, flat_: float = 0.72) -> None:
    """A tissue or a sheet crushed in a fist and let go: sharp ridges running every way over a lump, a loose end or two standing off. On z 0."""
    rng = np.random.default_rng(seed)
    a, t = np.meshgrid(np.arange(sides) / sides * 2 * math.pi, np.linspace(0.02, math.pi - 0.02, rings + 1))
    a = a + (np.arange(rings + 1) % 2)[:, None] * math.pi / sides
    d = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1)
    far = np.full(d.shape[:2], 0.72)
    for k in range(7):  # creases: where a plane through the lump comes out
        way = rng.normal(size=3)
        way /= np.linalg.norm(way)
        q = d @ way - rng.uniform(-0.5, 0.5)
        far = far + (0.17 if k < 4 else 0.09) * (1 - np.minimum(np.abs(q) / (0.42 if k < 4 else 0.22), 1.0)) ** 1.2 - 0.03
    for _ in range(2):  # ends
        way = np.r_[rng.normal(size=2), rng.uniform(0, 0.8)]
        way /= np.linalg.norm(way)
        far = far + 0.5 * np.clip((d @ way - 0.86) / 0.14, 0, 1) ** 1.3
    v = d * (far * r)[..., None] * (1, 1, flat_)
    v[..., 2] -= v[..., 2].min()
    v[..., 2] = np.maximum(v[..., 2] - r * 0.12, 0)
    shade = np.clip(0.72 + 0.42 * (far - 0.6), 0.62, 1.08)
    dye = np.c_[np.outer(shade.ravel(), tint[:3]), np.zeros(shade.size)]
    f = [q for j in range(rings) for i in range(sides) for e in [(i + 1) % sides] for o in [j % 2] for q in
         (((j * sides + i, (j + 1) * sides + i, j * sides + e), (j * sides + e, (j + 1) * sides + i, (j + 1) * sides + e)) if not o else ((j * sides + i, (j + 1) * sides + i, (j + 1) * sides + e), (j * sides + i, (j + 1) * sides + e, j * sides + e)))]
    p.add(v.reshape(-1, 3), f, mat, np.clip(dye, 0, 1), smooth=False)


def beads(p: Mesh, way: np.ndarray, r: float, mat: str, tint: Tint, sides: int = 8, rings: int = 5) -> int:
    """Pearls on a string along `way`, one against the other. Gives how many."""
    q = np.asarray(way, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    many = int(run[-1] / (2 * r))
    c = np.stack([np.interp((np.arange(many) + 0.5) * 2 * r, run, q[:, k]) for k in range(3)], -1)
    t = np.linspace(0.01, math.pi - 0.01, rings + 1)
    prof = [(r * math.sin(a), -r * math.cos(a)) for a in t]
    for x in c:
        p.lathe(prof, mat, sides, tuple(x), tint)
    return many


def oblong_box(p: Mesh, w: float, d: float, h: float, r: float, mat: str, tint: Tint, *, soft: float = 0.002, n: int = 3, top: bool = True, at_: tuple[float, float, float] = (0, 0, 0)) -> None:
    """A box with round upright corners and a softened upper edge, on z 0: tins, cakes of soap, sharpeners, lids. w, d, h over all."""
    x, y, z = at_
    ring = lambda s, zz: raise_(oblong(x - w / 2 + s, y - d / 2 + s, x + w / 2 - s, y + d / 2 - s, max(r - s, 1e-4), n), z + zz)
    loops(p, [ring(soft * 0.4, 0), ring(0, soft * 0.6), ring(0, h - soft), ring(soft * 0.3, h - soft * 0.3), ring(soft, h)], mat, tint, cap=top)


def laundered(p: Mesh, w: float, d: float, leaves: int, thick: float, mat: str, tint: Tint, *, seed: int = 0, hem: bool = True, slump: float = 0.004, buried: bool = False) -> float:
    """A garment folded by hand and laid down, z 0 to about leaves * thick, middle at the origin: its fat round fold toward -y, the leaves to be counted at its sides, none quite over the next, its top wrinkled and sunk at the corners, a seam along one edge. buried: something lies on it, and only its sides are made. Gives how high it is."""
    rng = np.random.default_rng(seed)
    f1, f2, f3, f4 = rng.uniform(0, 6.28, 4)
    n = 3 if buried else 5
    base = oblong(-w / 2, -d / 2, w / 2, d / 2, [0.012, 0.007, 0.007, 0.012], n)
    fine: list[np.ndarray] = []  # more corners along the straight sides, so that they can wander
    for a, b in zip(base, np.roll(base, -1, 0), strict=True):
        far = float(np.linalg.norm(b - a))
        fine += [a + (b - a) * k / max(1, round(far / 0.036)) for k in range(max(1, round(far / 0.036)))]
    ring = np.array(fine)
    mid = np.array([0.0, 0.0])
    a = np.arctan2(ring[:, 1] / d, ring[:, 0] / w)
    front_ = np.clip((-ring[:, 1] / d - 0.30) / 0.20, 0, 1)
    corner = np.clip((np.abs(ring[:, 0]) / w * 2 + np.abs(ring[:, 1]) / d * 2 - 1.35) / 0.65, 0, 1)
    high = leaves * thick
    rows, tones = [], []
    for k in range(leaves):
        slip = 0.0022 * np.sin(a * 2 + f1 + k * 2.1) + 0.0014 * np.sin(a * 5 + f2 + k * 1.3)
        for z, out, dark in ((0.10, -0.0028, 0.6), (0.5, 0.0004, 1.0), (0.90, -0.0026, 0.72)):
            one = front_ * (1.0 if leaves > 1 else 0.0)  # in front there is one fold round all of them
            zz = (k + z) * thick
            round_ = 0.0055 * (np.sqrt(np.clip(1 - (2 * zz / high - 1) ** 2, 0, 1)) - 0.72)
            r = ring + (ring - mid) / np.linalg.norm(ring - mid, axis=1, keepdims=True) * ((out + slip) * (1 - one) + (round_ + 0.0012 * np.sin(ring[:, 0] * 70 + f3)) * one)[:, None]
            sink = slump * corner * (zz / high) ** 1.5
            rows.append(np.c_[r, zz - sink + 0.0011 * np.sin(a * 3 + f4) * (zz / high)])
            tones.append(dark)
    t = np.repeat(np.asarray(tones), len(ring))
    t = t * (1 - np.tile(front_, len(rows))) + (0.80 + 0.22 * np.repeat(np.linspace(0, 1, len(rows)), len(ring))) * np.tile(front_, len(rows))
    v = np.vstack(rows)
    m = len(ring)
    p.add(v, [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(len(rows) - 1) for i in range(m)], mat, np.c_[np.clip(np.outer(t, tint[:3]), 0, 1), 0 * t], np.c_[np.tile(np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))], len(rows)), v[:, 2]], True)

    def lift(x: np.ndarray, y: np.ndarray) -> np.ndarray:  # wrinkles that run in from its sides and out of the fold
        e = np.clip(1 - np.abs(x / w * 2) ** 5, 0, 1) * np.clip(1 - np.abs(y / d * 2) ** 5, 0, 1)  # without a ridge along its diagonals: by a low lamp one sees it
        ridge = lambda q: 1 - np.abs(np.sin(q)) ** 0.6
        return e * (0.0030 + 0.0034 * ridge(x * 26 + y * 17 + f1) * np.sin(y * 21 + f2) + 0.0028 * ridge(y * 33 - x * 19 + f3) * np.sin(x * 17 + f4) + 0.0015 * np.sin(x * 60 + y * 23 + f2))
    if buried:
        return high
    inner = rows[-1][:, :2] * 0.93
    under = inner * 0.9
    loops(p, [rows[-1], np.c_[inner, high * 0.985 - slump * corner * 0.7 + lift(inner[:, 0], inner[:, 1]) - 0.0002], np.c_[under, high * 0.985 - slump * corner * 0.5 + lift(under[:, 0], under[:, 1]) - 0.0016]], mat, [dim_(tint, tones[-1]), dim_(tint, 1.02), dim_(tint, 1.02)])  # its rim, and a strip that runs in under the sheet
    gx, gy = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 11))
    # a square bent into the same rounded outline, so that both meet along it
    far_ = np.maximum(np.maximum(np.abs(gx), np.abs(gy)), 1e-9)
    turn_ = np.arctan2(gy, gx)
    order = np.argsort(np.arctan2(inner[:, 1] / d, inner[:, 0] / w))
    ang = np.arctan2(inner[:, 1] / d, inner[:, 0] / w)[order]
    qx, qy = (np.interp(turn_, np.r_[ang[-1] - 2 * math.pi, ang, ang[0] + 2 * math.pi], np.r_[inner[order[-1], c], inner[order, c], inner[order[0], c]]) * far_ for c in (0, 1))
    c_ = np.clip((np.abs(qx) / w * 2 + np.abs(qy) / d * 2 - 1.35) / 0.65, 0, 1)
    top_ = np.stack([qx, qy, high * 0.985 - slump * c_ * 0.7 + lift(qx, qy)], -1).reshape(-1, 3)
    p.add(top_, [(j_ * 11 + i_, j_ * 11 + i_ + 1, (j_ + 1) * 11 + i_ + 1, (j_ + 1) * 11 + i_) for j_ in range(10) for i_ in range(10)], mat, dim_(tint, 1.02), top_[:, :2], True)
    if hem:  # sewn: a line of small stitches in a groove, a finger from its open edge
        x = np.linspace(-w / 2 + 0.010, w / 2 - 0.010, 13)
        y = np.full(13, d / 2 - 0.020) + 0.0015 * np.sin(x * 40 + f1)
        for o, k in ((0.0, 0.72), (0.0045, 0.78)):
            yy = y + o
            zz = high * 0.985 - slump * 0.3 * (np.abs(x) / w * 2) ** 6 + lift(x, yy) + 0.0006
            p.add(np.vstack([np.c_[x, yy - 0.0006, zz], np.c_[x, yy + 0.0006, zz]]), [(i, i + 1, 14 + i, 13 + i) for i in range(12)], mat, dim_(tint, k))
    return high
