"""Shapes the hand knows, and cloth: what the rooms of `ladder` are put together from beside kit.py's boxes and tubes. World axes of the frame that is current, metres."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from drape import fall, shapes, throw
from drape import sheet as cloth
from kit import PLAIN, Mesh, Tint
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


def loops(p: Mesh, rings: Sequence[np.ndarray], mat: str, tint: Tint | Sequence[Tint] = PLAIN, smooth: bool = True, cap: bool = False, first: bool = False) -> None:
    """A skin over rings of equally many corners, each counterclockwise as seen from where the last one lies. tint: one, or one for each ring. cap closes the last one, first the first."""
    n = len(rings[0])
    v = np.vstack(rings)
    t = np.repeat(np.asarray(tint, float), n, 0) if np.ndim(tint) == 2 else tint
    f: list[Sequence[int]] = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 1) for i in range(n)]
    if cap:
        f.append(range((len(rings) - 1) * n, len(rings) * n))
    if first:
        f.append(range(n)[::-1])
    p.add(v, f, mat, t, smooth=smooth)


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
def dyed(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, hue: Callable[[int, int], Tint], rear: Tint | None = None) -> None:
    """drape.patched for half the triangles: a colour for each cell in front, and behind, if anybody can stand there, one colour in cells twice as tall."""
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
