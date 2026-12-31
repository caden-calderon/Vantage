"""Cloth that hangs, lies and folds by its own weight: curtains gathered on a rod, a quilt thrown over a bed, a towel over a rail, a coat on its peg. A sheet of small springs, worked out here once and kept in
out/cloth, so that building again costs nothing.

    first = len(p.faces); couch(p, 2.0)
    throw(p, lambda u, v: np.c_[...], 28, 36, "wool", tint, onto=range(first, len(p.faces)))      # falls on what was built since `first`
    curtain(p, x0, x1, z0, z1, "curtain", tint)                                                  # one panel, y the wall side

All in the frame that is current when called, metres, z up.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Iterable

import numpy as np
from kit import PLAIN, ROOT, Mesh, Tint
from mathutils import Vector
from mathutils.bvhtree import BVHTree

KEPT = ROOT / "out/cloth"
STEP = 1 / 90


def shapes(p: Mesh, faces: Iterable[int]) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Faces already in a mesh, back in the frame that is current now."""
    m = np.linalg.inv(p.frames[-1])
    every = np.vstack(p.verts)
    some = [p.faces[i] for i in faces]
    used = sorted({k for f in some for k in f})
    new = {k: i for i, k in enumerate(used)}
    return every[used] @ m[:3, :3].T + m[:3, 3], [tuple(new[k] for k in f) for f in some]


def fall(q: np.ndarray, rest: np.ndarray, pins: np.ndarray, *, onto: tuple[np.ndarray, list] | None = None, floor: float | None = None, wall: float | None = None, seconds: float = 2.4, stiff: float = 0.25,
         thick: float = 0.005, rub: float = 0.5, rounds: int = 14, wind: float = 0.0, seed: int = 0) -> np.ndarray:
    """q (nv, nu, 3): where the sheet starts. rest (nv, nu, 2): its own flat coordinates, metres. pins (nv, nu): True where it is held. stiff: 0 silk, 1 canvas. wall: nothing goes past this y."""
    key = hashlib.sha1(b"".join(repr(np.shape(a)).encode() + np.round(np.asarray(a, float), 5).tobytes() for a in (q, rest, pins)) + repr((floor, wall, seconds, stiff, thick, rub, rounds, wind, seed, 4)).encode()
                       + (np.round(onto[0], 4).tobytes() + repr(onto[1]).encode() if onto else b"")).hexdigest()[:20]
    file = KEPT / f"{key}.npy"
    if file.exists():
        return np.load(file).astype(float)
    x, was = q.astype(float).copy(), q.astype(float).copy()
    nv, nu = x.shape[:2]
    free = np.where(pins, 0.0, 1.0)[..., None]
    rng = np.random.default_rng(seed)
    was -= free * rng.normal(0, 2e-4, x.shape)
    # Springs along, across, on the slant, and over two cells against sharp folds; sorted so that no two of a kind share a corner and all can be pulled at once.
    ties = []
    for dj, di, k in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.35), (1, -1, 0.35), (0, 2, stiff), (2, 0, stiff)):
        jj, ii = np.mgrid[0 : nv - dj, max(0, -di) : nu - max(0, di)]
        jj, ii = jj.ravel(), ii.ravel()
        span = max(abs(di), dj)
        order = (ii // span) % 2 if di else (jj // span) % 2
        for c in (0, 1):
            a, b = (jj[order == c], ii[order == c]), (jj[order == c] + dj, ii[order == c] + di)
            if len(a[0]):
                ties.append((a, b, np.linalg.norm(rest[a] - rest[b], axis=-1)[:, None], k, span == 2))
    tree = BVHTree.FromPolygons([Vector(v) for v in onto[0]], onto[1], epsilon=0.0) if onto else None
    n = round(seconds / STEP)
    for step in range(n):
        slow = 0.985 if step < n * 0.7 else 0.93
        push = np.array([0, 0, -9.81]) * STEP * STEP
        if wind:
            push = push + np.array([0, wind * math.sin(step * 0.05) * STEP * STEP, 0])
        x, was = x + free * ((x - was) * slow + push), x
        for _ in range(rounds):
            for a, b, long, k, bend in ties:
                d = x[b] - x[a]
                far = np.linalg.norm(d, axis=-1, keepdims=True)
                wa, wb = free[a], free[b]
                pull = (far - long) / np.maximum(far, 1e-9)
                if bend:  # it may be longer than flat? never; shorter only against its stiffness
                    pull = np.minimum(pull, 0) * 1.0
                pull = pull * k / np.maximum(wa + wb, 1e-9) * d
                x[a] += wa * pull
                x[b] -= wb * pull
            if floor is not None:
                under = x[..., 2] < floor + thick
                x[..., 2] = np.where(under, floor + thick, x[..., 2])
                was[..., :2] = np.where(under[..., None], was[..., :2] + (x - was)[..., :2] * rub, was[..., :2])
            if wall is not None:
                x[..., 1] = np.minimum(x[..., 1], wall - thick)
        if tree:
            flat = x.reshape(-1, 3)
            old = was.reshape(-1, 3)
            held = pins.ravel()
            for i in range(len(flat)):
                if held[i]:
                    continue
                at, way, _, _ = tree.find_nearest(Vector(flat[i]), 0.09)
                if at is None:
                    continue
                at, way = np.array(at), np.array(way)
                deep = thick - (flat[i] - at) @ way
                if 0 < deep < 0.09:
                    flat[i] += way * deep
                    slip = flat[i] - old[i]
                    old[i] += (slip - way * (slip @ way)) * rub
    KEPT.mkdir(parents=True, exist_ok=True)
    # Several builders may want the same cloth at once: nobody reads half a file.
    part = file.with_name(f"{key}.{os.getpid()}.npy")
    np.save(part, x.astype(np.float32))
    part.replace(file)
    return x


def _along(q: np.ndarray, off: float, most: int) -> np.ndarray:
    """Rows of points, the first axis the one that is cut anew: curves through them, then only as many points as keep every chord within `off` of its curve."""
    n = len(q)
    if n < 3:
        return q
    s = np.linspace(0, n - 1, (n - 1) * most + 1)
    ext = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
    i = np.minimum(s.astype(int), n - 2)
    f = (s - i).reshape(-1, *[1] * (q.ndim - 1))
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    fine = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    keep, at, last = [0], 0, len(fine) - 1
    while at < last:
        to = at + 1
        while to < last:
            one, two, mid = fine[at, ..., :3], fine[to + 1, ..., :3], fine[at + 1 : to + 1, ..., :3]
            way = two - one
            way = way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
            away = mid - one
            away = np.linalg.norm(away - (away * way).sum(-1, keepdims=True) * way, axis=-1)
            # A single stray thread does not make the whole panel finer.
            if np.percentile(away.max(0), 92) > off:
                break
            to += 1
        keep.append(to)
        at = to
    return fine[keep]


def rounder(x: np.ndarray, rest: np.ndarray, *more: np.ndarray, mm: float = 1.0, most: int = 5) -> tuple[np.ndarray, ...]:
    """A fallen sheet with its folds round: more points where it bends, fewer where it hangs straight, so that nothing is off by more than `mm`. more: anything else that goes by the same grid, as colours do.
    For whoever makes the faces of a fallen sheet himself: `x, rest = rounder(x, rest)` before that."""
    q = np.concatenate([x, *(np.asarray(m, float).reshape(*x.shape[:2], -1) for m in (rest, *more))], -1)
    q = _along(np.swapaxes(_along(np.swapaxes(q, 0, 1), mm / 1000, most), 0, 1), mm / 1000, most)
    cut = np.cumsum([3, *(np.asarray(m).size // (x.shape[0] * x.shape[1]) for m in (rest, *more))])[:-1]
    return tuple(np.split(q, cut, -1))


def sheet(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint | np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] = PLAIN, thick: float = 0.004, back: bool = True, mm: float = 1.0) -> None:
    """Puts a fallen sheet into the mesh, both its sides and its edge. tint: one, or fn(a, b) over its flat metres giving one for each corner; colours that must meet sharply want p.faces of their own: see `patched`.
    mm: how far off a true fold may be; 0 leaves the grid as it is."""
    if mm and np.ndim(tint) == 2:
        x, rest, tint = rounder(x, rest, tint, mm=mm)  # type: ignore[arg-type]
        tint = tint.reshape(-1, tint.shape[-1])
    elif mm:
        x, rest = rounder(x, rest, mm=mm)
    nv, nu = x.shape[:2]
    a, b = np.gradient(x, axis=1), np.gradient(x, axis=0)
    way = np.cross(a, b)
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
    uv = rest.reshape(-1, 2)
    t = tint(uv[:, 0], uv[:, 1]) if callable(tint) else tint
    q = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    front, rear = (x + way * thick / 2).reshape(-1, 3), (x - way * thick / 2).reshape(-1, 3)
    p.add(front, q, mat, t, uv, True)
    if back:
        p.add(rear, [(f[0], f[3], f[2], f[1]) for f in q], mat, t, uv, True)  # cut along the same diagonal as the front, or the two would cross in a tight fold
        rim = [*range(nu), *(j * nu + nu - 1 for j in range(1, nv)), *((nv - 1) * nu + i for i in range(nu - 2, -1, -1)), *(j * nu for j in range(nv - 2, 0, -1))]
        m = len(rim)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(front[rim], axis=0), axis=1))]
        p.add(np.vstack([front[rim], rear[rim]]), [(k, m + k, m + (k + 1) % m, (k + 1) % m) for k in range(m)], mat, np.asarray(t)[rim * 2] if np.ndim(t) == 2 else t, np.c_[np.r_[run, run], np.repeat((0, thick), m)], True)


def patched(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, hue: Callable[[int, int], Tint], thick: float = 0.006) -> None:
    """The same with a colour for each cell, hue(i, j): quilts and granny squares."""
    first = len(p.faces)
    sheet(p, x, rest, mat, PLAIN, thick, mm=0)
    nv, nu = x.shape[:2]
    many = (nv - 1) * (nu - 1)
    for k in range(2 * many):
        j, i = divmod(k % many, nu - 1)
        p.tints[first + k] = np.tile(np.asarray(hue(i, j), float), (len(p.tints[first + k]), 1))


def throw(p: Mesh, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint=PLAIN, *, onto: Iterable[int] | None = None, hue: Callable[[int, int], Tint] | None = None,
          pins: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, thick: float = 0.006, slack: float = 1.0, **how) -> np.ndarray:
    """A sheet let go from where start(u, v) has it, a little above what it is to lie on, and flat there: nu by nv cells. slack above 1: cut larger than it is held, so that it falls into folds. Gives where it came to lie."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[nv // 2], axis=0), axis=1))]
    down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, nu // 2], axis=0), axis=1))]
    rest = np.stack(np.meshgrid(along * slack, down * slack), -1)
    held = np.zeros(u.shape, bool) if pins is None else np.asarray(pins(u, v), bool)
    x = fall(q, rest, held, onto=shapes(p, onto) if onto is not None else None, thick=thick * 0.8, **how)
    if hue:
        patched(p, x, rest, mat, hue, thick)
    else:
        sheet(p, x, rest, mat, tint, thick)
    return x


def curtain(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str, tint: Tint = PLAIN, *, full: float = 2.0, folds: int = 0, deep: float = 0.03, tied: float | None = None, tie_to: float = 0.0, cell: float = 0.042,
            seed: int = 0, lean: float = 0.0, floor: float | None = None, stiff: float = 0.12) -> np.ndarray:
    """One panel hanging from a rod at height z1 between x0 and x1, its hem at z0, y 0 the plane of the rod, the room toward -y. full: how much wider it is cut. tied: height at which a cord draws it in toward x tie_to.
    lean: how far its hem is pushed along x, as somebody left it."""
    span = abs(x1 - x0)
    folds = folds or max(3, round(span / 0.095))
    nu, nv = max(folds * 5, round(span * full / cell)), max(8, round((z1 - z0) / 0.12))
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    rng = np.random.default_rng(seed)
    even = np.interp(u[0], np.linspace(0, 1, folds + 1), np.r_[0, np.sort(np.linspace(0, 1, folds + 1)[1:-1] + rng.normal(0, 0.16 / folds, folds - 1)), 1])
    wave = np.sin(even * folds * 2 * math.pi + rng.uniform(0, 6))
    swell = 0.6 + 0.4 * np.sin(v * 2.2 + 0.5)
    q = np.stack([x0 + (x1 - x0) * np.broadcast_to(even, u.shape) + lean * (1 - v) ** 2, -deep * wave * swell, z0 + (z1 - z0) * v], -1)
    rest = np.stack([u * span * full, v * (z1 - z0)], -1)
    # Gathered wider than it is deep, the rest of the cloth goes into the folds.
    pins = v > 1 - 1e-6
    if tied is not None:
        band = np.abs(z0 + (z1 - z0) * v - tied) < 0.55 * (z1 - z0) / nv
        way = np.clip(1 - np.abs(q[..., 2] - tied) / (z1 - z0) * 1.6, 0, 1)
        q[..., 0] = q[..., 0] * (1 - 0.8 * way) + (tie_to + (q[..., 0] - (x0 + x1) / 2) * 0.16) * 0.8 * way
        q[band, 0] = tie_to + (np.broadcast_to(even, u.shape)[band] - 0.5) * 0.1
        q[band, 1] = -0.03 + 0.028 * np.broadcast_to(wave, u.shape)[band]
        pins = pins | band
    x = fall(q, rest, pins, floor=floor, wall=0.035, seconds=1.6, stiff=stiff, rounds=10, seed=seed)
    sheet(p, x, rest, mat, tint, 0.002)
    return x
