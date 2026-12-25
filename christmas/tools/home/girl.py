"""The girl's room: she is eight, films everything, and makes her own pictures. World axes of the plan, floor at 0."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from borrow import borrow, put
from drape import KEPT, curtain, fall
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import woven
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from prints import covered, hang
from sills import cloth
from small import cable, flatly, ink, pencil, sheet
from things import (
    at,
    ball,
    crumple,
    dim,
    disc,
    glow,
    level,
    puff,
    quad,
    rod,
    rounded,
    shade,
    star,
)
from walls import DOORS, on

WHITE: Tint = (0.44, 0.42, 0.38, 0)
"""Furniture he painted for her, trim's own white gone a little warm."""
CURTAIN = srgb("#d8b460", "curtain")
CLAY: Tint = (0.8, 0.78, 0.72, 0)


# --- Cloth that the bedrooms and the bath share, all of it let fall by drape.py
def bulk(*things: Mesh) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """What a cloth may lie on: meshes built aside, in one."""
    v, f, n = [], [], 0
    for m in things:
        v += m.verts
        f += [tuple(i + n for i in q) for q in m.faces]
        n += m.count
    return np.vstack(v), f


def outward(x: np.ndarray) -> np.ndarray:
    """Which way a sheet (nv, nu, 3) faces."""
    way = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)


def lay(start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, onto: tuple[np.ndarray, list] | None = None, slack: float = 1.0, held: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, **how) -> tuple[np.ndarray, np.ndarray]:
    """drape.throw without the showing: where a sheet comes to lie, and its flat metres. The room may see it from the side where u crossed with v points."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    run = lambda line: np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] * slack
    rest = np.stack(np.meshgrid(run(q[nv // 2]), run(q[:, nu // 2])), -1)
    return fall(q, rest, np.zeros(u.shape, bool) if held is None else np.asarray(held(u, v), bool), onto=onto, **how), rest


def show(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint = PLAIN, hue: Callable[[int, int], Tint] | None = None, thick: float = 0.005, sewn: int = 0, puffed: float = 0.004, back: bool = True, rim: bool = True, lining: Callable[[int, int], Tint] | None = None) -> None:
    """A fallen sheet in the mesh. back, rim: whether its other side and the edge between the two are made; lining: the colours of the other side, if they are not the same. hue(i, j): a colour for each cell. sewn: stitched through along every so many cells, the wadding standing up between."""
    if sewn:
        j, i = np.indices(x.shape[:2])
        x = x + outward(x) * np.where((i % sewn == 0) | (j % sewn == 0), -puffed, puffed)[..., None]
    (nv, nu), way, uv = x.shape[:2], outward(x) * thick / 2, rest.reshape(-1, 2)
    each = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    top, low = (x + way).reshape(-1, 3), (x - way).reshape(-1, 3)
    first = len(p.faces)
    p.add(top, each, mat, tint, uv, True)
    if back:  # split along the same slant as the front: along the other, a twisted cell of the back comes out through it
        p.add(low, [(f[0], f[3], f[2], f[1]) for f in each], mat, tint, uv, True)
    if rim:
        rim_ = [*range(nu), *(j * nu + nu - 1 for j in range(1, nv)), *((nv - 1) * nu + i for i in range(nu - 2, -1, -1)), *(j * nu for j in range(nv - 2, 0, -1))]
        m = len(rim_)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top[rim_], axis=0), axis=1))]
        p.add(np.vstack([top[rim_], low[rim_]]), [(k, m + k, m + (k + 1) % m, (k + 1) % m) for k in range(m)], mat, hue(0, 0) if hue else tint, np.c_[np.r_[run, run], np.repeat((0, thick), m)], True)
    for k in range(len(each) * (1 + back) if hue else 0):
        j, i = divmod(k % len(each), nu - 1)
        p.tints[first + k] = np.tile(np.asarray((lining if lining and k >= len(each) else hue)(i, j), float), (4, 1))


def spare(x: np.ndarray, rest: np.ndarray, nu: int, nv: int) -> tuple[np.ndarray, np.ndarray]:
    """The same sheet in nu by nv cells: again and again the row or the column goes that lies nearest to the straight line between its neighbours."""
    for axis, want in ((0, nv + 1), (1, nu + 1)):
        while x.shape[axis] > want:
            q, r = np.moveaxis(x, axis, 0), np.moveaxis(rest, axis, 0)
            way = np.linalg.norm(np.diff(r, axis=0), axis=-1)
            t = (way[:-1] / (way[:-1] + way[1:]))[..., None]
            off = np.linalg.norm(q[1:-1] - q[:-2] * (1 - t) - q[2:] * t, axis=-1)
            k = 1 + int(np.argmin((off**2).mean(1) * (way[:-1] + way[1:]).mean(1)))
            x, rest = np.delete(x, k, axis), np.delete(rest, k, axis)
    return x, rest


def body(x: np.ndarray) -> Mesh:
    """A sheet that has come to rest, for the next one to lie on."""
    m, (nv, nu) = Mesh(), x.shape[:2]
    m.add((x + outward(x) * 0.004).reshape(-1, 3), [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)], "cloth_plain")
    return m


def height(x: np.ndarray, a: float, b: float) -> float:
    """How high a sheet lies at a place."""
    d = np.hypot(x[..., 0] - a, x[..., 1] - b).ravel()
    near = np.argsort(d)[:4]
    return float(np.average(x[..., 2].ravel()[near], weights=1 / (d[near] + 1e-3)))


def plump(p: Mesh, w: float, d: float, tint: Tint, fill: float = 0.085, nu: int = 16, nv: int = 11, dent: tuple[float, float, float, float] | None = None, seed: int = 0, mat: str = "cloth_plain", hem: Tint | None = None, seconds: float = 1.5) -> np.ndarray:
    """A pillow: two sheets of w by d sewn together at their rims and blown up to `fill` metres of feathers on the average, less than they could hold, so that they crease. It lies on z 0, middle at the origin.
    dent: x, y and height of the middle of a head and how round it is (metres). hem: colour of the case's open end, at +x. Gives its upper side, for `height`."""
    n = (nu + 1) * (nv + 1)
    file = KEPT / f"p{hashlib.sha1(repr((w, d, fill, nu, nv, dent, seed, seconds, 8)).encode()).hexdigest()[:19]}.npy"
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1))
    rest = np.stack([u * w / 2, v * d / 2], -1)
    grid = np.arange(n).reshape(nv + 1, nu + 1)
    rim = (np.abs(u) == 1) | (np.abs(v) == 1)
    under = np.where(rim, grid, grid + n)
    if file.exists():
        x = np.load(file).astype(float)
    else:
        rng = np.random.default_rng(seed)
        up = 0.03 * np.cos(u * math.pi / 2) * np.cos(v * math.pi / 2)
        x = np.vstack([np.c_[rest.reshape(-1, 2), (0.05 + s * up).ravel()] for s in (1, -1)]) + rng.normal(0, 6e-4, (2 * n, 3))
        was, ties = x.copy(), []
        for g in (grid, under):
            for dj, di, k in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.3), (1, -1, 0.3), (0, 2, 0.1), (2, 0, 0.1)):
                jj, ii = (q.ravel() for q in np.mgrid[0 : nv + 1 - dj, max(0, -di) : nu + 1 - max(0, di)])
                part = (ii // max(abs(di), dj)) % 2 if di else (jj // dj) % 2
                for c in (0, 1):
                    a, b = (jj[part == c], ii[part == c]), (jj[part == c] + dj, ii[part == c] + di)
                    ties.append((g[a], g[b], np.linalg.norm(rest[a] - rest[b], axis=-1)[:, None], k, max(abs(di), dj) == 2))
        steps = round(seconds * 90)
        lumps = 1 + 0.55 * np.sin(u * 3.1 + seed) * np.sin(v * 2.7 + seed * 1.7) + 0.35 * np.sin(u * 7 + seed * 2.1) * np.sin(v * 5 + seed)  # feathers go where they like
        for step in range(steps):
            push = np.zeros_like(x)
            bulge = 0.0
            for g, s in ((grid, 1), (under, -1)):
                q = x[g]
                area = s * np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0))
                bulge += float((area * q).sum()) / 3
                np.add.at(push, g.ravel(), (lumps[..., None] * area / np.maximum(np.linalg.norm(area, axis=-1, keepdims=True), 1e-9)).reshape(-1, 3))
            push = push * 55 * min(1.0, max(0.0, 1 - bulge / (fill * w * d))) - (0, 0, 9.8)
            x, was = x + (x - was) * (0.97 if step < steps * 0.7 else 0.86) + push / 8100, x
            for _ in range(12):
                for a, b, long, k, bend in ties:
                    e = x[b] - x[a]
                    far = np.linalg.norm(e, axis=-1, keepdims=True)
                    pull = (far - long) / np.maximum(far, 1e-9)
                    pull = (np.minimum(pull, 0) if bend else pull) * k / 2 * e
                    x[a] += pull
                    x[b] -= pull
                x[:, 2] = np.maximum(x[:, 2], 0.002)
            if dent and step > steps * 0.25:
                e = x[:n] - dent[:3]
                far = np.linalg.norm(e, axis=1, keepdims=True)
                x[:n] = np.where(far < dent[3], np.array(dent[:3]) + e / np.maximum(far, 1e-9) * dent[3], x[:n])
        # Creases that run out from the corners and the seams, and round the dent, finer than the feathers push them.
        q = x[grid]
        fold = np.zeros_like(u)
        for k, (cx, cy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            far, turn = np.hypot((u - cx) * w / 2, (v - cy) * d / 2), np.arctan2((v - cy) * d, (u - cx) * w)
            fold += np.exp(-(((far - 0.09) / 0.075) ** 2)) * np.sin(turn * 9 + seed + k * 1.9)
        fold += 0.7 * np.exp(-((1 - np.abs(v)) / 0.3)) * np.sin(u * 17 + seed + v)
        fold += 0.6 * np.sin(u * 6 + v * 9 + seed) * np.sin(u * 11 - v * 4 + seed * 2) * (1 - u**2) * (1 - v**2)
        x[:n] += (outward(q) * (0.008 * fold * (1 - u**8) * (1 - v**8))[..., None]).reshape(-1, 3)
        KEPT.mkdir(parents=True, exist_ok=True)
        np.save(file, x.astype(np.float32))
    outer = lambda i, j: i in (0, nu - 1) or j in (0, nv - 1)  # of its underside only what its rim does not hide
    faces = [f for g, s in ((grid, 1), (under, -1)) for j in range(nv) for i in range(nu) if s > 0 or outer(i, j) for f in [(g[j, i], g[j, i + 1], g[j + 1, i + 1], g[j + 1, i])[::s]]]
    used = sorted({int(k) for f in faces for k in f})
    new = {k: i for i, k in enumerate(used)}
    first = len(p.faces)
    p.add(x[used], [[new[int(k)] for k in f] for f in faces], mat, tint, np.vstack([rest.reshape(-1, 2)] * 2)[used], smooth=True)
    for k in range(first, len(p.faces)) if hem else ():
        if k - first < nu * nv and (k - first) % nu == nu - 2:
            p.tints[k] = np.tile(np.asarray(hem, float), (4, 1))
    return x[:n].reshape(nv + 1, nu + 1, 3)


def towel(p: Mesh, x0: float, x1: float, front: float, back: float, tint: Tint, stripes: Sequence[tuple[float, float, Tint]] = (), *, y: float = -0.06, r: float = 0.009, thick: float = 0.013, nx: int = 5, mat: str = "wool", seed: int = 0) -> None:
    """Folded once lengthways and hung over a rail at z 0 and y, a wall behind it at y 0: front hangs down toward -y. One thick piece with round edges. stripes: from and to, metres up from its front hem, and their colour."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 6.28, 2)
    cuts = sorted({0.0, 0.004, 0.02, front * 0.5, front * 0.8, *(q for u, v, _ in stripes for q in (u, v))})
    out = r + thick / 2
    way = [(-out, z - front, -1.0, 0.0) for z in cuts] + [(out * math.cos(t), 0.004 + out * math.sin(t), math.cos(t), math.sin(t)) for t in np.linspace(math.pi, 0, 6)] + [(out, -back * k, 1.0, 0.0) for k in (0.2, 0.6, 0.98, 1.0)]
    c = np.sin(np.linspace(-1, 1, nx + 1) * math.pi / 2 * 0.96) / math.sin(math.pi / 2 * 0.96)
    ring = np.r_[np.c_[c, np.ones(nx + 1)], np.c_[c[::-1], -np.ones(nx + 1)]]  # its face, then its other side
    n = len(ring)
    loops, run = [], [0.0]
    for k, (yy, z, ny, nz) in enumerate(way):
        low = min(1.0, max(0.0, -z / front) * 1.6)
        fat = thick / 2 * (0.35 if k in (0, len(way) - 1) else 1.0)
        half = (x1 - x0) / 2 * (0.965 + 0.035 * low)
        x = ring[:, 0] * half
        slack = 0.0075 * low * (np.sin(x * 19 + a) + 0.5 * np.sin(x * 33 + b + z * 5)) if ny < 0 else 0.0
        side = np.abs(ring[:, 0]) > 0.999
        f = ring[:, 1] * fat * np.where(side, 0.45, 1.0) - 0.004 * low * (ny < 0) * np.cos(ring[:, 0] * math.pi / 2)
        loops.append(np.c_[(x0 + x1) / 2 + x + 0.006 * math.sin(seed) * low, y + yy + ny * f - slack, z + nz * f + 0.003 * np.sin(x * 11 + b) * (k < 2)])
        run.append(run[-1] + 0.05)
    v = np.vstack(loops)
    m = len(loops)
    first = len(p.faces)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loops[2], axis=0), axis=1))]
    d = np.r_[0, np.cumsum([np.linalg.norm(q[nx // 2] - o[nx // 2]) for o, q in pairwise(loops)])]
    p.add(v, [((j) * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)] + [tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))], mat, tint, np.stack(np.meshgrid(u, d), -1).reshape(-1, 2), smooth=True)
    for f in range(first, len(p.faces) - 2):
        j = (f - first) // n
        if j < len(cuts) - 1:
            z = (cuts[j] + cuts[j + 1]) / 2
            for lo, hi, dye in stripes:
                if lo < z < hi:
                    p.tints[f] = np.tile(np.asarray(dye, float), (4, 1))


def hung(p: Mesh, top: np.ndarray, long: float, wide: float, nv: int, mat: str, hue: Callable[[int, int], Tint], *, onto: tuple[np.ndarray, list] | None = None, wall: float = -0.004, thick: float = 0.004, stiff: float = 0.15, seed: int = 0, waves: float = 3.5, back: bool = False,
         tie: tuple[float, float] | None = None, cells_: tuple[int, int] = (0, 0), seams: float = 0.0, rim: bool = True) -> np.ndarray:
    """The front of a garment from its shoulder line `top` (n, 3, left to right as one looks at it), long metres down and `wide` round its hem, a wall behind it at y 0. tie: how far down a belt draws it in, and to what share of its width. seams: its sides are held in the plane y 0, where the back is sewn on, and run out by so many metres to the hem."""
    nu = len(top) - 1
    v = np.linspace(0, 1, nv + 1)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top, axis=0), axis=1))]
    size = run[-1] + (wide - run[-1]) * np.clip((1 - v) * 1.6, 0, 1)
    rng = np.random.default_rng(seed)
    u = run / run[-1]
    wave = np.sin(u * 2 * math.pi * waves + rng.uniform(0, 6)) + 0.4 * np.sin(u * 2 * math.pi * waves * 1.9 + rng.uniform(0, 6))
    q = np.repeat(np.asarray(top, float)[None], nv + 1, 0)
    q[..., 2] -= long * (1 - v)[:, None]
    q[..., 1] -= 0.02 * np.sin(u * math.pi) * np.clip((1 - v) * 3, 0, 1)[:, None] * (1 + wave)
    held = np.repeat((v > 1 - 1e-6)[:, None], nu + 1, 1)
    if tie:
        row = int(np.argmin(np.abs((1 - v) * long - tie[0])))
        q[row, :, 0] = q[row, :, 0].mean() + (q[row, :, 0] - q[row, :, 0].mean()) * tie[1]
        q[row, :, 1] *= 0.8
        held[row] = True
    if seams:
        q[..., 0] += np.linspace(-1, 1, nu + 1) * seams * (1 - v[:, None])
        q[:, [0, -1], 1] = 0
        held[:, [0, -1]] = True
    rest = np.stack([u * size[:, None], np.repeat((v * long)[:, None], nu + 1, 1)], -1)
    x = fall(q, rest, held, onto=onto, wall=wall, seconds=1.5, stiff=stiff, thick=thick, rounds=10, seed=seed)
    show(p, *(spare(x, rest, *cells_) if cells_[0] else (x, rest)), mat, hue=hue, thick=0.0 if seams else thick, back=back, rim=rim)
    return x


def sleeve(p: Mesh, way: Sequence[Sequence[float]], radius: Sequence[float], mat: str, tint: Tint, seed: int = 0, sides: int = 9, fine: int = 3, flat_: float = 0.75, shut: bool = False) -> None:
    """An empty sleeve or leg along the points: flatter than it is wide, creased across where it bends. shut: one sees dark in its open end, and not through it."""
    q = np.asarray(way, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    c = np.stack([np.interp(s, range(len(q)), q[:, k]) for k in range(3)], -1)
    c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
    r = np.interp(s, range(len(q)), radius)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = np.cross(d, (0.0, 1.0, 0.03))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    a = np.arange(sides + 1) / sides * 2 * math.pi
    crease = 1 + 0.09 * np.sin(np.outer(s, np.ones(len(a))) * 4.4 + 2 * np.sin(a + seed) + seed) + 0.07 * np.sin(a * 3 + seed + s[:, None] * 0.9)
    v = c[:, None] + (r[:, None] * crease)[..., None] * (np.cos(a)[None, :, None] * out[:, None] + flat_ * np.sin(a)[None, :, None] * np.cross(d, out)[:, None])
    m = sides + 1
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    uv = np.stack(np.meshgrid(a * float(r.max()), run), -1).reshape(-1, 2)
    p.add(v.reshape(-1, 3), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(c) - 1) for i in range(sides)], mat, tint, uv, smooth=True)
    if shut:
        p.poly([tuple(e) for e in v[-1, :-1] - d[-1] * 0.004], mat, dim(tint, 0.2))


def in_sight(p: Mesh, first: int, *where: tuple[float, float, float, float, float, float], lamps: Sequence[dict] = (), step: float = 0.42) -> None:
    """Leaves out what no eye and no lamp ever reaches: the mattress under the quilt, the backs of books, what stands behind a cupboard's door. where: boxes eyes may be in, as for seen_only; lamps: Asset.lamps.
    The page draws only the fronts of faces, so what turns its back to an eye hides nothing from it. In a smooth skin what shares an edge with a face that is seen stays as well. Kept in out/cloth."""
    v = np.vstack(p.verts)
    faces = p.faces[first:]
    eyes = np.array([(x, y, z) for x0, y0, z0, x1, y1, z1 in where for x in np.linspace(x0, x1, max(2, round((x1 - x0) / step) + 1)) for y in np.linspace(y0, y1, max(2, round((y1 - y0) / step) + 1)) for z in np.linspace(z0, z1, 3)])
    eyes = np.vstack([eyes, *[np.asarray(k["at"], float)[None] + (0, 0, dz) for k in lamps for dz in (0.03, -0.03)]])
    file = KEPT / f"s{hashlib.sha1(np.round(v, 4).tobytes() + repr(faces).encode() + np.round(eyes, 3).tobytes() + b"2").hexdigest()[:19]}.npy"
    if file.exists():
        keep = np.load(file)
    else:
        tree = BVHTree.FromPolygons([Vector(q) for q in v], faces, epsilon=0.0)
        order = np.random.default_rng(1).permutation(len(eyes))
        spots = [Vector(eyes[i]) for i in order]
        seen, last = np.zeros(len(faces), bool), 0
        for i, f in enumerate(faces):
            q = v[list(f)]
            c = q.mean(0)
            n = np.cross(q - c, np.roll(q, -1, 0) - c).sum(0)
            long = np.linalg.norm(n)
            if long < 1e-12:
                continue
            way = Vector(n / long)
            marks = [Vector(c) + way * 0.0008, *(Vector(c + (k - c) * 0.94) + way * 0.0008 for k in q[:6])]
            for t in (last, *range(len(spots))):  # who saw the last one often sees this one too
                for mark in marks if (spots[t] - marks[0]).dot(way) > 0 else ():
                    ray = spots[t] - mark
                    far, here = ray.length, mark
                    ray.normalize()
                    for _ in range(12):
                        hit, normal, _, gone = tree.ray_cast(here, ray, far)
                        if hit is None:
                            seen[i] = True
                            break
                        if normal.dot(ray) > 0:  # its front is toward the eye
                            break
                        here, far = hit + ray * 0.0004, far - gone - 0.0004
                    if seen[i]:
                        break
                if seen[i]:
                    last = t
                    break
        touched = {k for i in np.flatnonzero(seen) if p.smooth[first + i] for k in faces[i]}
        keep = seen | np.array([p.smooth[first + i] and sum(k in touched for k in f) > 1 for i, f in enumerate(faces)])
        KEPT.mkdir(parents=True, exist_ok=True)
        np.save(file, keep)
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[first:] = [q for q, k in zip(part[first:], keep, strict=True) if k]


def drawn(p: Mesh, x0: float, x1: float, z0: float, z1: float, hue: Callable[[float], Tint] | Tint, *, full: float = 1.9, folds: int = 6, seed: int = 0, backs: bool = True, frill: float = 0.03, mat: str = "curtain", every: int = 5, cells_: tuple[int, int] = (0, 0), **how) -> np.ndarray:
    """drape.curtain, with a hue across its flat width (a function of 0 to 1) and a gathered heading that stands up over its rod. cells_: how many of its columns and rows are kept."""
    span, nv = abs(x1 - x0), max(8, round((z1 - z0) / 0.12))
    x = curtain(Mesh(), x0, x1, z0, z1, mat, PLAIN, full=full, folds=folds, seed=seed, cell=max(0.042, span * full / folds / every), **how)
    nu = x.shape[1] - 1
    rest = np.stack(np.meshgrid(np.linspace(0, span * full, nu + 1), np.linspace(0, z1 - z0, nv + 1)), -1)
    dye = hue if callable(hue) else (lambda u: hue)
    if cells_[0]:
        x, rest = spare(x, rest, *cells_)
        nu = x.shape[1] - 1
    mid = (rest[0, 1:, 0] + rest[0, :-1, 0]) / 2 / (span * full)
    if frill:
        rest = np.concatenate([rest, rest[-1:] + (0, frill)])
        x = np.concatenate([x, x[-1:] * (1, 1.7, 1) + (0, 0, frill)])
    low = lambda j: 0.86 if j == 0 else 1.0  # its hem is double
    show(p, x, rest, mat, hue=lambda i, j: dim(dye(float(mid[i])), low(j)), thick=0.003, back=backs)
    return x


def lamp(a: Asset, room: str, tint: Tint, tall: float = 0.66, much: float = 0.4, hue: str = "#ffc070", mat: str = "glaze", foot: Sequence[tuple[float, float]] = ((0.07, 0), (0.07, 0.018), (0.056, 0.03), (0.1, 0.11), (0.105, 0.18), (0.06, 0.27), (0.028, 0.3), (0.012, 0.33), (0.012, 0.42)), pleats: int = 11, on_: bool = True) -> None:
    """things.lamp_table in fewer faces: a thrown foot, a pleated shade that is hot where its bulb stands. on_: False, and it is plain cloth."""
    p, k = a.near, tall / 0.66
    p.lathe(rounded([(r * k, z * k) for r, z in foot], 2), mat, 16, tint=tint)
    if on_:
        shade(p, 0.38 * k, 0.205 * k, 0.12 * k, 0.26 * k, hue, pleats=pleats)
        a.lamp("table", (0, 0, 0.5 * k), much, room=room, size=0.03)
        return
    n = pleats * 2
    t = np.arange(n + 1) / n * 2 * math.pi
    q = [np.c_[(r * k + 0.003 * (-1) ** np.arange(n + 1)) * np.cos(t), (r * k + 0.003 * (-1) ** np.arange(n + 1)) * np.sin(t), np.full(n + 1, z * k)] for r, z in ((0.205, 0.38), (0.12, 0.64))]
    f = [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
    p.add(np.vstack(q), f, "curtain", (0.5, 0.47, 0.42, 0), smooth=True)
    p.add(np.vstack(q) * (0.985, 0.985, 1), [(g[0], g[3], g[2], g[1]) for g in f], "curtain", (0.46, 0.43, 0.38, 0), smooth=True)


# --- Clothes, and what is folded, drawn outright: one closed skin each, so that nothing gapes from the side
def eased(q: np.ndarray, fine: int) -> np.ndarray:
    """Rows of numbers with `fine - 1` more between each two, on a smooth line through them (Catmull and Rom)."""
    q = np.asarray(q, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)


def garment(p: Mesh, rows: Sequence[Sequence[float]], mat: str, tint: Tint, *, n: int = 22, fine: int = 2, seed: int = 0, drapes: int = 5, tone: Callable[[int, int], Tint] | None = None, wall: float | None = None, neck: bool = True, even: int = 0) -> np.ndarray:
    """An empty garment as one skin round and round, front toward -y. rows from its neck down: height, half width, half depth, how deep its folds run, middle y. drapes: folds round it. wall: a y it does not go past.
    tone(i, j): a colour for each cell, i from the middle of its back round by the right, j from the top. Gives its skin (rows, n + 1, 3); the middle of its front is column n / 2."""
    q = eased(np.asarray(rows, float), 8 if even else fine)
    if even:  # so many rows all of one height, for checks
        run = np.r_[0, np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1])))]
        q = np.stack([np.interp(np.linspace(0, run[-1], even + 1), run, k) for k in q.T], -1)
    rng = np.random.default_rng(seed)
    a, b, c = rng.uniform(0, 6.28, 3)
    t = np.arange(n + 1) / n * 2 * math.pi + math.pi / 2
    k, s = np.cos(t), np.sin(t)
    z, w, d, deep, mid = (q[:, i : i + 1] for i in range(5))
    ridge = lambda q: 1 - 2 * np.abs(np.sin(q / 2)) ** 0.8  # cloth breaks into ridges, with wide valleys between
    fold = 0.75 * ridge(t * drapes + a + z * 1.3) + 0.45 * ridge(t * (drapes + 2) + b - z * 1.9) + 0.25 * np.sin(t * 2 + c + z * 9)
    crease = 0.0035 * np.sin(z * 41 + t * 3 + a) * np.sin(t * 4 + z * 13 + b) * np.clip(d / 0.03, 0, 1)
    x = np.sign(k) * np.abs(k) ** 0.8 * (np.maximum(w, 0) + 0.35 * deep * fold)
    y = mid + np.sign(s) * np.abs(s) ** 0.8 * (np.maximum(d, 0.004) + deep * (0.4 + fold) + crease)
    if wall is not None:
        y = np.minimum(y, wall - 0.002)
    v = np.stack([x, y, np.broadcast_to(z, x.shape) + 0.006 * np.sin(t * 3 + c) * (np.arange(len(q)) == len(q) - 1)[:, None]], -1)
    m, last = n + 1, len(q) - 1
    around, down = t * float(q[:, 1].mean()) * 1.2, np.r_[0, np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1])))]
    first = len(p.faces)
    dark = 1 + 0.2 * np.clip(fold, -1.2, 0.8) * np.clip(deep / 0.02, 0, 1)  # what lies in a fold is in its own shade, finer than light is kept
    dark = np.broadcast_to(dark, x.shape)
    p.add(v.reshape(-1, 3), [((j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1, j * m + i) for j in range(last) for i in range(n)], mat, np.c_[np.outer(dark.ravel(), tint[:3]), np.zeros(dark.size)], np.stack(np.meshgrid(around, -down), -1).reshape(-1, 2), smooth=True)
    for f in range(first, len(p.faces)) if tone else ():
        j, i = divmod(f - first, n)
        t4 = np.array([dark[j + 1, i], dark[j + 1, i + 1], dark[j, i + 1], dark[j, i]])
        p.tints[f] = np.c_[np.outer(t4, tone(i, j)[:3]), np.zeros(4)]
    # Up into it from below: the hem's other side, then dark
    centre, k = np.array([0, float(q[-1, 4]), 0]), min(1.0, 0.05 / max(1e-6, float(q[-2, 0] - q[-1, 0])))
    low, up = v[-1], ((v[-1] + (v[-2] - v[-1]) * k) - centre) * (0.95, 0.72, 1) + centre
    hem = np.asarray(tone(0, last - 1) if tone else tint, float)
    p.add(np.vstack([low, up]), [(i, m + i, m + i + 1, i + 1) for i in range(n)], mat, np.vstack([np.tile(hem * (0.6, 0.6, 0.6, 1), (m, 1)), np.tile(hem * (0.12, 0.12, 0.12, 1), (m, 1))]), smooth=True)
    if neck:
        p.poly([tuple(e) for e in v[0, :-1] - (0, 0, 0.004)], mat, dim(hem, 0.3))
    return v


def limp(p: Mesh, way: Sequence[Sequence[float]], thick: float, mat: str, tint: Tint | Callable[[int, int], Tint], ground: Callable[[float, float], float] = lambda x, y: 0.0, *, across: int = 6, fine: int = 2, seed: int = 0, lift: float = 0.0) -> np.ndarray:
    """An empty sleeve, leg or body lying flat: along (x, y, half width), rounded off at its sides and ends, creased across, down on `ground`. Gives its skin (rows, across + 1, 3)."""
    q = eased(np.asarray(way, float), fine)
    d = np.gradient(q[:, :2], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    c = np.sin(np.linspace(-1, 1, across + 1) * math.pi / 2)
    s = np.linspace(0, 1, len(q))[:, None]
    xy = q[:, None, :2] + (np.c_[d[:, 1], -d[:, 0]][:, None] * q[:, 2:3, None]) * c[None, :, None]
    end = np.clip(np.minimum(s, 1 - s) * (len(q) - 1) / 0.9, 0.25, 1) ** 0.5
    z = lift + 0.001 + thick * np.sqrt(np.clip(1 - np.abs(c) ** 3, 0, 1))[None] * end * (1 + 0.2 * np.sin(s * 17 + c * 3 + seed) + 0.14 * np.sin(s * 31 - c * 5 + seed * 2))
    z = z + np.array([[ground(float(a), float(b)) for a, b in row] for row in xy])
    v = np.concatenate([xy, z[..., None]], -1)
    m = across + 1
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))]
    first = len(p.faces)
    p.add(v.reshape(-1, 3), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(q) - 1) for i in range(across)], mat, PLAIN if callable(tint) else tint, np.stack(np.meshgrid(c * float(q[:, 2].max()), run), -1).reshape(-1, 2), smooth=True)
    for f in range(first, len(p.faces)) if callable(tint) else ():
        j, i = divmod(f - first, across)
        p.tints[f] = np.tile(np.asarray(tint(i, j), float), (4, 1))
    return v


def pressed(p: Mesh, w: float, d: float, leaves: int, thick: float, mat: str, tint: Tint, *, seed: int = 0, ny: int = 4, wob: float = 0.004, droop: float = 0.006, open_: float = 0.012, hem: Tint | None = None) -> None:
    """Cloth folded over and over and laid down: one ribbon to and fro, its round folds at both ends of x, its edges at -y and y not quite one over the other. On z 0, middle at the origin, `leaves` times `thick` high."""
    rng = np.random.default_rng(seed)
    path, reach = [], w / 2 - thick / 2
    for j in range(leaves):
        s, z = (-1) ** j, (j + 0.5) * thick
        a = -s * (reach - (rng.uniform(0, open_) if j == 0 else 0))
        b = s * (reach - (rng.uniform(0, open_ * 1.6) if j == leaves - 1 else 0))
        path += [(x, z, j) for x in np.linspace(a, b, 4)]
        if j < leaves - 1:
            path.append((b + s * thick * 0.5, z + thick / 2, j + 0.5))
    q = np.array(path)
    v = np.linspace(-1, 1, ny + 1)
    off = rng.uniform(-0.5, 0.5, leaves + 1) * open_
    a, b = rng.uniform(0, 6.28, 2)
    x = np.broadcast_to(q[:, :1], (len(q), ny + 1))
    y = d / 2 * v[None] + np.interp(q[:, 2], range(leaves + 1), off)[:, None]
    high = (q[:, 1:2] / (leaves * thick)) ** 1.5
    z = q[:, 1:2] + high * (wob * np.sin(x * 23 + a + y * 9) * np.sin(y * 19 + b) - droop * (np.abs(v[None]) ** 3 + np.abs(x / (w / 2)) ** 4))
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]
    grid = np.stack([x, y, np.maximum(z, thick * 0.45)], -1)
    show(p, grid, np.stack([np.broadcast_to(run[:, None], x.shape), np.broadcast_to(y, x.shape)], -1), mat, tint, hue=(lambda i, j: hem if i in (0, ny - 1) else tint) if hem else None, thick=thick * 0.9)


def pleated(p: Mesh, x0: float, x1: float, z0: float, z1: float, hue: Tint, *, folds: int = 7, deep: float = 0.055, seed: int = 0, lean: float = 0.0, mat: str = "curtain", per: int = 5, head: float = 0.032, backs: bool = True) -> None:
    """A lined curtain on a rod at z1 behind it, y 0 the rod's middle: pinched at its heading, from there down in deep folds to a level hem, sewn double. Drawn, not dropped: hung for years, it knows its folds."""
    rng = np.random.default_rng(seed)
    tall, wide = z1 - z0, (x1 - x0) / folds
    #        height, depth, how far a fold curls round behind itself, how much of the lean
    rows = ((z0, 1.0, 0.105, 1.0), (z0 + 0.075, 1.0, 0.105, 0.93), (z0 + tall * 0.55, 0.9, 0.095, 0.3), (z1 - 0.16, 0.5, 0.05, 0.02), (z1 - 0.07, 0.24, -0.03, 0.0), (z1 + head, 0.4, 0.02, 0.0))
    size, turn, shift = rng.uniform(0.72, 1.12, folds), rng.uniform(-0.09, 0.09, folds), np.r_[0, rng.uniform(-0.14, 0.14, folds - 1), 0]
    f = np.arange(folds * per + 1) / per
    i = np.minimum(f.astype(int), folds - 1)
    g = f - i
    x = []
    for k, (z, much, curl, way) in enumerate(rows):
        loose = min(1.0, (len(rows) - 1 - k) / 3)
        c = i + g + np.interp(f, range(folds + 1), shift) * loose + (curl + 0.02 * loose * np.sin(i * 2.4 + k)) * np.sin(4 * math.pi * g)
        y = -0.017 - deep * much * np.interp(g, (0, 1), (1, 1)) * size[i] * (0.5 - 0.5 * np.cos(2 * math.pi * g)) ** (0.8 + 0.3 * loose)
        x.append(np.c_[x0 + wide * c + lean * way + deep * turn[i] * (0.5 - 0.5 * np.cos(2 * math.pi * g)) * loose, y, np.full(len(f), z) + (0.003 * np.sin(i * 1.7 + seed) if k == 0 else 0)])
    x = np.array(x)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[2], axis=0), axis=1))]
    rest = np.stack(np.meshgrid(run, [r[0] - z0 for r in rows]), -1)
    show(p, x, rest, mat, hue=lambda i, j: dim(hue, 0.88 if j == 0 else 0.92 if j == len(rows) - 2 else 1.0), thick=0.003, back=backs, rim=False)


FLEX = srgb("#b8a684", "plastic")


def wired(p: Mesh, side: str, x: float, y: float, way: Sequence[Sequence[float]], z: float = 0.3, *, upper: bool = True, tint: Tint = FLEX, r: float = 0.0028, fine: int = 4) -> None:
    """A flex from a lamp, along `way` (plan metres), and its plug in the socket that walls.outlet has at that place on the wall."""
    dz = 0.022 if upper else -0.022
    with on(p, side, x, y, z + dz):
        p.bevel_box((-0.012, -0.026, -0.011), (0.012, -0.0066, 0.011), 0.004, "plastic", tint)
        near, out = np.array([(0, -0.026, 0), (0, -0.042, -0.012)]), p.frames[-1]
    ends = np.linalg.solve(p.frames[-1], out @ np.c_[near, np.ones(2)].T)[:3].T
    cable(p, [*way, ends[1], ends[0]], r, tint, 4, fine)


def piped(p: Mesh, x: np.ndarray, mat: str, tint: Tint, r: float = 0.0032, every: int = 3) -> None:
    """A cord sewn into a pillow's seam: x as `plump` gives it."""
    ring = np.vstack([x[0, :-1], x[:-1, -1], x[-1, :0:-1], x[:0:-1, 0]])[::every]
    p.tube(np.vstack([ring, ring[:1]]), r, mat, 4, tint, caps=False)


def collar(p: Mesh, skin: np.ndarray, mat: str, tint: Tint, tall: float = 0.028, wide: float = 1.5, gap: int = 1) -> None:
    """A shirt's, on the neck of a `garment`: up, over and down again, open in front, its points lying on the chest."""
    ring, n = skin[0], skin.shape[1] - 1
    mid = ring[:-1].mean(0)
    col = np.arange(n + 1)
    near = np.exp(-((np.minimum(abs(col - n / 2 + gap), abs(col - n / 2 - gap)) / (n * 0.07)) ** 2))[:, None]
    up = mid + (ring - mid) * (1.06, 1.1, 1) + (0, 0, tall) - (0, 0, 0.35 * tall) * near
    over = mid + (ring - mid) * (1.13, 1.2, 1) + (0, 0, tall * 1.02) - (0, 0, 0.35 * tall) * near
    down = mid + (ring - mid) * (wide, wide * 1.15, 1) - np.c_[0 * col, 0.012 * near[:, 0], 0.004 + 0.034 * near[:, 0]]
    rows = np.stack([ring, up, over, down])
    m = n + 1
    cells_ = [i for i in range(n) if not n // 2 - gap <= i < n // 2 + gap]
    f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(3) for i in cells_]
    p.add(rows.reshape(-1, 3), [q[::-1] for q in f], mat, np.repeat(np.array([dim(tint, 0.7), dim(tint, 1.05), dim(tint, 1.05), dim(tint, 0.9)]), m, 0), smooth=True)
    p.add((rows - (0, 0, 0.0025)).reshape(-1, 3), f, mat, dim(tint, 0.6), smooth=True)


def buttoned(p: Mesh, skin: np.ndarray, mat: str, tint: Tint, first: int, last: int, wide: float = 0.03, many: int = 5, dye: Tint = (0.7, 0.68, 0.62, 0)) -> None:
    """The strip down a garment's front that its buttons sit on, from row to row of its skin."""
    line = skin[first : last + 1, (skin.shape[1] - 1) // 2] - (0, 0.0035, 0)
    k = len(line)
    p.add(np.vstack([line - (wide / 2, -0.003, 0), line - (wide / 2 - 0.003, 0, 0), line + (wide / 2 - 0.003, 0, 0), line + (wide / 2, 0.003, 0)]), [((c + 1) * k + i, c * k + i, c * k + i + 1, (c + 1) * k + i + 1) for c in range(3) for i in range(k - 1)], mat, tint, smooth=True)
    run = np.linspace(0.06, 0.94, many) * (k - 1)
    for q in run:
        c = np.array([np.interp(q, range(k), line[:, e]) for e in range(3)])
        with at(p, tuple(c), pitch=90):
            p.lathe([(0.0055, 0), (0.0052, 0.002), (0.0004, 0.0016)], "plastic", 8, tint=dye)


def over_chair(p: Mesh, mat: str, tint: Tint, *, half: float = 0.225, top: float = 1.0, low: float = 0.53, y: float = 0.245, lean: float = 0.1, thick: float = 0.05, tone: Callable[[int, int], Tint] | None = None, n: int = 26, fine: int = 2, seed: int = 0, cuff: Tint | None = None, sleeves: float = 0.42, even: int = 0) -> np.ndarray:
    """Put round the back of a chair as on somebody's shoulders, in the chair's own frame: its back's middle at y where z is top - 0.2, leaning back by `lean` for every metre up. half: half the chair's width and a little. Gives its skin."""
    mid = lambda z: y + (z - top + 0.2) * lean
    span = top - low
    rows = [(top + 0.034, 0.066, thick * 0.6, 0.0), (top + 0.026, 0.12, thick * 0.75, 0.0), (top + 0.002, half * 0.74, thick * 0.9, 0.002), (top - 0.05, half * 1.0, thick, 0.004), (top - 0.16, half * 1.02, thick, 0.006), (top - span * 0.62, half * 1.0, thick, 0.010), (top - span * 0.9, half * 1.03, thick, 0.012), (low, half * 1.0, thick * 0.96, 0.012)]
    skin = garment(p, [(*r, mid(r[0])) for r in rows], mat, tint, n=n, fine=fine, seed=seed, drapes=4, tone=tone, even=even)
    for k, s in enumerate((-1, 1)):
        a = top - 0.03
        way = [(s * half * 0.62, mid(a), top - 0.036), (s * (half * 0.97), mid(a - 0.06), a - 0.055), (s * (half + 0.04 - 0.012 * k), mid(a - 0.24) - 0.015 - 0.02 * k, a - 0.24), (s * (half + 0.028), mid(a - sleeves) - 0.02 - 0.045 * k, a - sleeves)]
        sleeve(p, way, [0.024, 0.055, 0.048, 0.04], mat, dim(tint, 0.95), seed + k, 9, 2, 0.6, shut=True)
        if cuff:
            d = np.array(way[3]) - way[2]
            e = np.array(way[3]) + d / np.linalg.norm(d) * 0.045
            sleeve(p, [way[3] - d * 0.02, e], [0.034, 0.032], mat, cuff, 0, 9, 1, 0.62, shut=True)
    return skin


# --- Joinery: what is planed and painted has rounded edges, and three millimetres of dark round whatever opens
def knob(p: Mesh, x: float, y: float, z: float, r: float = 0.016, tint: Tint | None = None, mat: str = "chrome", sides: int = 9) -> None:
    """Turned, on a front that faces -y."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(r * 0.55, 0), (r * 0.42, 0.01), (r, 0.02), (r * 0.8, 0.0275), (0.0004, 0.03)], mat, sides, tint=tint or srgb("#b08a40", "chrome"))


def front(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, mat: str, tint: Tint, *, gap: float = 0.003, thick: float = 0.016, field: bool = False) -> None:
    """A drawer's or a door's front, let into its opening and standing a little proud of the frame at y; the opening behind it is dark. field: a raised panel, its edges sloping to a groove."""
    quad(p, x0, z0, x1, z1, mat, (*(0.12 * k for k in tint[:3]), 0), y - 0.0004)
    p.bevel_box((x0 + gap, y - thick * 0.4, z0 + gap), (x1 - gap, y + thick * 0.6, z1 - gap), 0.0025, mat, tint)
    if field:
        m, s = min(0.05, (x1 - x0) * 0.16, (z1 - z0) * 0.2), 0.014
        yy, (a, b, c, d) = y - thick * 0.4, (x0 + m, z0 + m, x1 - m, z1 - m)
        for k, (g, h) in enumerate(((0.0, 0.0004), (0.005, 0.0004))):
            quad(p, a + g, b + g, c - g, d - g, mat, dim(tint, (0.42, 1.0)[k]), yy - h - 0.0003 * k)
        ring = [np.array([(a + g, yy - t, b + g), (c - g, yy - t, b + g), (c - g, yy - t, d - g), (a + g, yy - t, d - g)]) for g, t in ((0.005, 0.0008), (0.005 + s, 0.005))]
        p.add(np.vstack(ring), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)] + [(4, 5, 6, 7)], mat, dim(tint, 1.04))


def pinned(p: Mesh, w: float, h: float, tint: Tint, loose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0), belly: float = 0.004, n: int = 7, mat: str = "paper", rear: Tint = (0.95, 0.92, 0.85, 0)) -> Callable[[float, float], float]:
    """A sheet of paper on a wall, middle at the origin. loose: how far each corner has curled off it (left low, right low, right high, left high). Gives how far it stands off at a place, for what is printed on it."""
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def off(x: float | np.ndarray, z: float | np.ndarray) -> float | np.ndarray:
        a, b = np.asarray(x) / w * 2, np.asarray(z) / h * 2
        lift = belly * (1 - a**4) * (1 - b**4) * (0.6 + 0.4 * np.sin(a * 2.3 + b * 3.1))
        for (sx, sz), k in zip(corners, loose, strict=True):
            lift = lift + k * np.clip((sx * a + sz * b - 1.0) / 1.0, 0, 1) ** 2
        return lift + 0.0012
    p.grid(lambda u, v: np.c_[(u - 0.5) * w, -off((u - 0.5) * w, (v - 0.5) * h), (v - 0.5) * h], n, n, mat, tint)
    for (sx, sz), k in zip(corners, loose, strict=True):  # its white back, where one sees behind a corner
        if k > 0.01:
            def behind(u: np.ndarray, v: np.ndarray, sx: int = sx, sz: int = sz, k: float = k) -> np.ndarray:
                a, b = (v, u) if sx * sz > 0 else (u, v)
                x, z = sx * (0.5 - 2 / n * (1 - a)) * w, sz * (0.5 - 2 / n * (1 - b)) * h  # cell on cell with the front, and clear of it, or it comes through and shades it
                return np.c_[x, 0.0008 + 0.09 * k - off(x, z), z]
            p.grid(behind, 2, 2, mat, rear)
    return off


def sticky(p: Mesh, x: float, z: float, yaw: float = 45, long: float = 0.045, y: float = -0.0022) -> None:
    """A strip of tape gone yellow."""
    with at(p, (x, y, z), roll=yaw):
        quad(p, -long / 2, -0.0085, long / 2, 0.0085, "plastic", srgb("#c8b27c", "plastic"))


def book(p: Mesh, thick: float, deep: float, tall: float, hue: str, *, worn: float = 0.35, title: str = "", bands: int = 1) -> None:
    """Upright on z 0, its rounded back at y 0 toward -y, its left board at x 0. worn: how pale its corners and hinges have gone."""
    dye, b = ink(hue), 0.0022
    pale = dim((*(c * (1 - worn) + 0.6 * worn for c in dye[:3]), 0), 1.0)
    q = np.linspace(0, math.pi, 5)
    back = np.c_[thick / 2 - thick / 2 * np.cos(q), -0.16 * thick * np.sin(q)]
    rows = np.array([0, 0.03, 0.97, 1.0]) * tall
    v = np.vstack([np.c_[back, np.full(5, z)] for z in rows])
    t = np.array([pale if j in (0, 3) or i in (0, 4) else dye for j in range(4) for i in range(5)])
    p.add(v, [(j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i) for j in range(3) for i in range(4)], "paper", t, smooth=True)
    for x0, x1 in ((0, b), (thick - b, thick)):
        p.box((x0, 0, 0), (x1, deep, tall), "paper", dye, skip="bf")
    p.box((b, 0.001, 0.003), (thick - b, deep - 0.004, tall - 0.003), "paper", (0.92, 0.86, 0.7, 0), skip="lrbf")
    p.poly([(b, 0, tall - 0.0005), (thick - b, 0, tall - 0.0005), (thick / 2, 0.002, tall - 0.0005)], "paper", pale)
    for k in range(bands):
        z = tall * (0.74 - 0.52 * k)
        r = np.linspace(0.12, 0.88, 4)
        c = np.c_[thick * r, -0.16 * thick * np.sin(np.arccos(1 - 2 * r)) - 0.0007]
        p.add(np.vstack([np.c_[c, np.full(4, z + e)] for e in (0, tall * (0.1 if k else 0.045))]), [(i, i + 1, 5 + i, 4 + i) for i in range(3)], "paper", ink(title or "#c0a050"), smooth=True)


def shelved(p: Mesh, many: Sequence[tuple[float, float, float, str]], lean: dict[int, float], seed: int = 0, mark: Sequence[str] = ("#c0a050", "#e0d8c0", "#1c1a1e")) -> float:
    """Books in a row from x 0, backs near y 0: thick, deep, tall, hue. lean: which of them have sunk over, degrees to the left, onto the one before. Gives where the row ends."""
    rng, x = np.random.default_rng(seed), 0.0
    for k, (t, d, h, hue) in enumerate(many):
        q = lean.get(k, 0.0)
        x += h * math.sin(math.radians(q)) if q else 0.0
        with at(p, (x, float(rng.uniform(0, 0.014)), t * math.sin(math.radians(q))), float(rng.uniform(-1.5, 1.5)), roll=-q):
            book(p, t, d, h, hue, worn=float(rng.uniform(0.2, 0.5)), title=mark[k % len(mark)], bands=1 + k % 2)
        x += t / max(0.5, math.cos(math.radians(q))) + 0.0012
    return x


def spines(p: Mesh, many: Sequence[tuple[float, float, float, str]], lean: dict[int, float], seed: int = 0) -> float:
    """`shelved` with printed backs: thick, deep, tall, which of prints.SPINES (to book16 they are bound, from there paperbacks)."""
    rng, x = np.random.default_rng(seed), 0.0
    boards = ("#5a2420", "#23384f", "#6a5a3c", "#2e4632", "#4a4a55", "#7a6a5a", "#3a4a6e")
    for k, (t, d, h, name) in enumerate(many):
        q, bound = lean.get(k, 0.0), int(name[4:]) < 17
        x += h * math.sin(math.radians(q)) if q else 0.0
        round_ = 0.16 * t if bound else 0.03 * t
        with at(p, (x, float(rng.uniform(0, 0.014)), t * math.sin(math.radians(q))), float(rng.uniform(-1.5, 1.5)), roll=-q):
            covered(p, "wares", name, t, h, lambda u, v, t=t, h=h, r=round_: np.c_[t * u, -r * np.sin(u * math.pi) - 0.0002, h * v], 4, 1)
            over, b = 0.003 if bound else 0.0, 0.0022 if bound else 0.0005
            hue = ink(boards[(k * 3 + seed) % 7]) if bound else (0.8, 0.74, 0.6, 0)
            for x0, x1 in ((0, b), (t - b, t)):
                p.box((x0, 0, 0), (x1, d, h), "paper", hue, skip="bf")
            p.box((b, 0.001, over), (t - b, d - over, h - over), "paper", (0.92, 0.86, 0.7, 0) if bound else (0.8, 0.72, 0.52, 0), skip="lrbf")
            p.poly([(t * u, -round_ * math.sin(u * math.pi) - 0.0002, h - 0.0004) for u in (0, 0.25, 0.5, 0.75, 1)], "paper", dim(hue, 1.2))
        x += t / max(0.5, math.cos(math.radians(q))) + 0.0012
    return x


def slipper(p: Mesh, tint: Tint, left: bool, long: float = 0.26, lining: Tint = (0.85, 0.82, 0.75, 0)) -> None:
    """Of felt, open at the heel, its toe to -y, trodden flat: a sole with a thickness, an upper that goes in under itself, a rolled rim."""
    s, k = (-1 if left else 1), long / 0.26
    bend = lambda y: s * 0.012 * np.clip(-np.asarray(y) * 6, 0, 1)
    st = np.array(((0.13, 0.014), (0.108, 0.034), (0.03, 0.036), (-0.06, 0.045), (-0.11, 0.036), (-0.13, 0.014)))
    edge = np.vstack([st[:, ::-1], (st * (1, -1))[::-1, ::-1]])
    o = np.c_[edge[:, 0] + bend(edge[:, 1]), edge[:, 1]]
    n = len(o)
    with at(p, scale=k):
        loops = [np.c_[o * f, np.full(n, z)] for f, z in ((0.97, 0.0), (1.0, 0.012), (0.95, 0.017))]
        p.add(np.vstack(loops), [((i + 1) % n + j * n, i + j * n, n * (j + 1) + i, n * (j + 1) + (i + 1) % n) for j in range(2) for i in range(n)], "wool", dim(tint, 0.62), smooth=True)
        p.poly([tuple(q) for q in loops[-1][::-1]], "wool", lining)
        a = np.linspace(-0.12, math.pi + 0.12, 7)
        rows = ((0.012, 0.043, 0.050), (-0.03, 0.049, 0.055), (-0.075, 0.049, 0.044), (-0.114, 0.037, 0.031), (-0.137, 0.010, 0.014))
        v = np.vstack([np.c_[w * np.cos(a) + bend(y), np.full(7, y), 0.012 + h * np.clip(np.sin(a), 0, 1) ** 0.75 + 0.002 * np.sin(a * 5 + y * 90) - 0.006 * (np.sin(a) < 0)] for y, w, h in rows])
        p.add(v, [(j * 7 + i, j * 7 + i + 1, (j + 1) * 7 + i + 1, (j + 1) * 7 + i) for j in range(len(rows) - 1) for i in range(6)], "wool", tint, smooth=True)
        inner = v[:14].reshape(2, 7, 3) * (0.93, 1, 0.93) + (0, 0, 0.0005)  # and one sees into it
        p.add(inner.reshape(-1, 3), [(i, 7 + i, 8 + i, i + 1) for i in range(6)], "wool", dim(lining, 0.7), smooth=True)
        p.tube(v[:7] + (0, 0.003, 0.0), 0.0065, "wool", 3, lining, caps=False)


def pair_of(p: Mesh, w: float, long: float, top: float, mat: str, tint: Tint, *, wide: float, seed: int = 0, nu: int = 20, deep: float = 0.045, sleeves: Sequence[Sequence[float]] = (), round_: float = 0.045, tone: Callable[[int, int], Tint] | None = None, waist: float = 0.0, fine: int = 1) -> None:
    """A garment on its hanger, the hook over the origin, its shoulders `top` below; `wide` round its hem, `waist` how far down it is drawn in. Sleeves hang empty: how far out, how far forward, how far down each ends."""
    p.tube([(0.0, 0, 0.0), (0.014, 0, 0.016), (0.02, 0, 0), (0.002, 0, -0.03), (0, 0, -top - 0.012)], 0.0022, "metal", 4, caps=False)
    hem, z = wide / 3.2, -top
    rows = [(z + 0.004, 0.05, deep * 0.5, 0.0, 0.0), (z - 0.012, w * 0.27, deep * 0.62, 0.0, 0.0), (z - 0.05, w * 0.47, deep * 0.8, 0.002, 0.0), (z - 0.13, w * 0.49, deep, 0.006, 0.0)]
    if waist:
        rows += [(z - waist, w * 0.4, deep * 0.85, 0.01, 0.0), (z - waist - 0.16, w * 0.3 + hem * 0.33, deep, 0.02, 0.0)]
    else:
        rows += [(z - long * 0.5, (w * 0.47 + hem) / 2, deep, 0.01, 0.0)]
    garment(p, [*rows, (z - long * 0.8, hem * 0.95, deep, (0.048 if long > 0.6 else 0.025) * w, 0.0), (z - long, hem, deep * 1.05, (0.06 if long > 0.6 else 0.03) * w, 0.0)], mat, tint, n=nu, fine=fine, seed=seed, drapes=4, tone=tone)
    for k, way in enumerate(sleeves):
        s = -1 if k == 0 else 1
        x, y, far = way
        sleeve(p, [(s * w * 0.32, 0, z - 0.048), (s * (w * 0.49 - 0.004), 0, z - 0.09), (s * (w / 2 + x * 0.8), y * 0.4, z - 0.04 - far * 0.55), (s * (w / 2 + x), y, z - far)], [round_ * 0.45, round_, round_ * 0.92, round_ * 0.78], mat, dim(tint, 0.95), seed + k, 7, fine, 0.6, shut=True)


def cel(p: Mesh, w: float, h: float, *, man: tuple[float, float, float] | None = None, step: int = 0, house: tuple[float, float] | None = None, moon: tuple[float, float, float] | None = None, tracks: tuple[float, float] | None = None,
        ladder: tuple[float, float] | None = None, hill: float = 0.3, blank: bool = False, bare: bool = False) -> None:
    """One picture of her film, in felt pen on typing paper: upright, middle at the origin, places in it from 0 to 1. man: x, foot and height; step: how his legs go (0 stands on his ball); house: x and size;
    moon: x, z, radius; tracks: from where to where; ladder: x and how high; bare: only the pencil has been over it."""
    sheet(p, w, h, (0.98, 0.95, 0.86, 0))
    if blank:
        return
    b, layer = 0.05 * w, [0.0008]
    x_, z_ = (lambda u: -w / 2 + b + u * (w - 2 * b)), (lambda v: -h / 2 + b + v * (h - 2 * b))

    def shape(points: list[tuple[float, float]], dye: str) -> None:
        layer[0] += 0.0003
        p.poly([(x, -layer[0], z) for x, z in points], "paper", ink(dye))

    def line(u: tuple[float, float], v: tuple[float, float], dye: str, pen: float = 0.02) -> None:
        d = np.array(v) - u
        n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9) * pen * h / 2
        shape([tuple(np.array(u) - n), tuple(np.array(v) - n), tuple(np.array(v) + n), tuple(np.array(u) + n)], dye)

    def spot(x: float, z: float, r: float, dye: str, n: int = 7) -> None:
        shape([(x + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(n) / n * 2 * math.pi + 0.3], dye)

    pencil_ = "#8a8780"
    if bare:
        for k in range(3):
            line((x_(0), z_(hill) + 0.0004 * k), (x_(1), z_(hill + 0.04)), pencil_, 0.008)
    else:  # sky in strokes that do not quite meet, snow left as paper
        shape([(x_(0), z_(hill)), (x_(0.5), z_(hill + 0.07)), (x_(1), z_(hill + 0.02)), (x_(1), z_(1)), (x_(0), z_(1))], "#27386e")
        for k in range(3 if h > 0.1 else 0):
            line((x_(0.03), z_(0.5 + 0.17 * k)), (x_(0.6 + 0.12 * k), z_(0.53 + 0.17 * k)), "#3a4f8e", 0.05)
    if moon:
        spot(x_(moon[0]), z_(moon[1]), moon[2] * h, "#e8c84a" if not bare else "#d8d2c0", 10)
        spot(x_(moon[0]) + moon[2] * h * 0.3, z_(moon[1]) + moon[2] * h * 0.2, moon[2] * h * 0.16, "#c8a838" if not bare else pencil_, 6)
    if house:
        x, z, s = x_(house[0]), z_(hill - 0.04), house[1] * h
        shape([(x - s * 0.9, z), (x + s * 0.9, z), (x + s * 0.9, z + s * 0.7), (x - s * 0.9, z + s * 0.7)], "#a8483a")
        shape([(x - s * 1.1, z + s * 0.68), (x + s * 1.1, z + s * 0.68), (x + s * 0.7, z + s * 1.15), (x - s * 0.7, z + s * 1.15)], "#5a4038")
        shape([(x - s * 0.62, z + s * 0.22), (x - s * 0.2, z + s * 0.22), (x - s * 0.2, z + s * 0.52), (x - s * 0.62, z + s * 0.52)], "#f0d060")
        shape([(x + s * 0.2, z), (x + s * 0.5, z), (x + s * 0.5, z + s * 0.52), (x + s * 0.2, z + s * 0.52)], "#30303c" if step else "#7a5a30")
    if ladder:
        x, z0, z1 = x_(ladder[0]), z_(hill - 0.08), z_(ladder[1])
        for s in (-0.035, 0.035):
            line((x + s * h * 1.4, z0), (x + s * h, z1), "#c88a48", 0.018)
        for k in range(1, 7):
            z = z0 + (z1 - z0) * k / 7
            line((x - 0.045 * h, z), (x + 0.045 * h, z), "#c88a48", 0.014)
    if tracks:
        n = max(3, round(abs(tracks[1] - tracks[0]) * 11))
        for k in range(n):
            u = tracks[0] + (tracks[1] - tracks[0]) * (k + 0.5) / n
            spot(x_(u), z_(hill * 0.5 + (0.05 if k % 2 else -0.02)), 0.018 * h, "#8898b8", 5)
    if man:
        x, z, s = x_(man[0]), z_(man[1]), man[2] * h
        snow, coal = ("#f4f2ec", "#28242a") if not bare else ("#ebe7da", pencil_)
        if step:
            for k in (-1, 1):
                foot = (x + k * s * 0.13 * step + s * 0.03, z + (0.04 * s if k * step < 0 else 0))
                line((x + k * s * 0.05, z + s * 0.24), foot, coal, 0.022)
                line(foot, (foot[0] + s * 0.07, foot[1]), coal, 0.024)
        z += s * 0.14 if step else 0
        for r, c in ((0.21, 0.2), (0.15, 0.5), (0.11, 0.72)):
            spot(x, z + s * c, s * r * 1.06, "#7888b0" if not bare else pencil_)
            spot(x, z + s * c, s * r, snow)
        line((x - s * 0.13, z + s * 0.8), (x + s * 0.13, z + s * 0.8), coal, 0.018)
        shape([(x - s * 0.08, z + s * 0.8), (x + s * 0.08, z + s * 0.8), (x + s * 0.07, z + s * 0.95), (x - s * 0.07, z + s * 0.95)], coal)
        shape([(x + s * 0.02, z + s * 0.69), (x + s * 0.17, z + s * 0.7), (x + s * 0.02, z + s * 0.735)], "#e07a20" if not bare else pencil_)
        for k in (-1, 1):
            line((x + k * s * 0.12, z + s * 0.52), (x + k * s * 0.27, z + s * (0.6 if k * (step or 1) > 0 else 0.42)), "#6a4a2c", 0.015)


def seen_only(p: Mesh, first: int, *where: tuple[float, float, float, float, float, float]) -> None:
    """Leaves out every face that turns its back on all eyes there can be: undersides, what stands against a wall. where: boxes eyes may be in, (x0, y0, z0, x1, y1, z1); half a space sees a face if a corner of one does.
    Quads that run to a point (the poles of round things) become the triangles they are."""
    eyes = np.array([(x, y, z) for x0, y0, z0, x1, y1, z1 in where for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    v, keep = np.vstack(p.verts), []
    for i in range(first, len(p.faces)):
        q = v[list(p.faces[i])]
        if len(q) == 4:
            thin = np.linalg.norm(q - np.roll(q, -1, 0), axis=1) < 7e-4
            if thin.sum() == 1:
                left = [k for k in range(4) if k != int(np.argmax(thin))]
                p.faces[i], p.uvs[i], p.tints[i], q = tuple(p.faces[i][k] for k in left), p.uvs[i][left], p.tints[i][left], q[left]
        c = q.mean(0)
        n = np.cross(q - c, np.roll(q, -1, 0) - c).sum(0)
        size = np.linalg.norm(n)
        if size > 1e-12 and ((eyes - c) @ (n / size)).max() > (0 if len(q) == 3 else -0.02):  # a quad may be bent a little
            keep.append(i)
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[first:] = [part[i] for i in keep]


def curtain_backs(p: Mesh, spans: tuple[tuple[float, float, int], ...], z0: float, z1: float, y: float, tint: Tint, hold: float = 0.36, keep: float = 0.62) -> None:
    """What the street sees of a curtain, in the wall's frame: the page draws only the front of a cloth. spans: from, to, tied to which side."""
    with at(p, (0, y + 0.012, 0), 180):
        for x0, x1, tie in spans:
            cloth(p, False, -x1, -x0, z0, z1, 0, tint, 1.0, 0.13, 0.02, -tie, hold=hold, keep=keep)


def closet_leaves(a: Asset) -> None:
    """Two leaves, folded half open: the first turns at the jamb, the second runs back to the track."""
    p, w, h, t, fold = a.near, 0.455, 2.0, 0.013, 62.0
    tip = (-8.635 + w * math.cos(math.radians(fold)), 2.572 - w * math.sin(math.radians(fold)))
    for (x, y), yaw, knob in (((-8.635, 2.572), -fold, False), (tip, fold, True)):
        with at(p, (x, y, 0), yaw):
            p.box((0.004, -t, 0.014), (w - 0.004, t, h), "oak", DOORS, skip="b")
            for z0, z1 in ((0.12, 0.92), (1.04, h - 0.1)):
                for s in (-1, 1):  # a sunk field on each face
                    with at(p, (w / 2, 0, 0), 0 if s < 0 else 180):
                        quad(p, -w / 2 + 0.07, z0, w / 2 - 0.07, z1, "oak", dim(DOORS, 0.7), -t - 0.0008)
                        quad(p, -w / 2 + 0.082, z0 + 0.016, w / 2 - 0.078, z1 - 0.008, "oak", dim(DOORS, 1.06), -t - 0.0016)
            if knob:
                ball(p, (0.05, -t - 0.02, 0.98), 0.017, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    p.box((-8.65, 2.55, 0), (-7.72, 2.65, 0.006), "oak", dim(DOORS, 0.8), skip="blr")  # the board between the two carpets
    a.solid_poly([(-8.65, 2.55), (tip[0] - 0.02, tip[1] - 0.02), (tip[0] + 0.03, tip[1] - 0.02), (-8.19, 2.55)])
    a.solid_box(-8.65, 2.6, -7.72, 2.7)


HORSES = ("#b06a78", "#d8c4b4", "#8a4a5c", "#c99a94", "#d8c4b4", "#7a5a78")
LINEN: Tint = (0.56, 0.54, 0.495, 0)
"""White cotton, on `trim`: cloth_plain starts from a grey that cannot be brought up to it."""


def frame(p: Mesh, wide: float, long: float, mat: str, tint: Tint, tall: float = 1.0, post: float = 0.036) -> Mesh:
    """A bed's woodwork, head at the wall on y 0, foot toward -y. Gives what a quilt may hang against."""
    x, hard = wide / 2, Mesh()
    for s in (-1, 1):
        a, b = sorted((s * (x - 0.012), s * (x + 0.012)))
        p.bevel_box((a, -long, 0.16), (b, -0.03, 0.3), 0.004, mat, tint)
        p.lathe(rounded([(post * 0.7, 0), (post * 0.95, 0.02), (post, 0.06), (post, tall - 0.03), (post * 0.62, tall - 0.005), (post * 0.6, tall + 0.012), (post * 1.05, tall + 0.05), (post * 0.7, tall + 0.09), (0.0004, tall + 0.1)], 1), mat, 14, (s * (x + 0.012), -0.036, 0), tint)
        p.lathe([(post * 0.7, 0), (post * 0.9, 0.02), (post * 0.9, 0.31), (0.0004, 0.325)], mat, 8, (s * (x - 0.012), -long + 0.02, 0), tint)
        hard.box((a - 0.004, -long, 0.1), (b + 0.004, 0, 0.32), mat)
    p.bevel_box((-x, -long - 0.012, 0.16), (x, -long + 0.012, 0.3), 0.004, mat, tint)
    hard.box((-x, -long - 0.016, 0.1), (x, -long + 0.016, 0.32), mat)
    return hard


def mattress(wide: float, long: float, z0: float, z1: float, tint: Tint = LINEN) -> Mesh:
    m = Mesh()
    puff(m, (-wide / 2 + 0.012, -long + 0.012, z0), (wide / 2 - 0.012, -0.045, z1), 0.05, "trim", tint, 0.006, 3, skip="b")
    return m


def give(p: Mesh, m: Mesh, seen: Callable[[np.ndarray], bool] = lambda c: True) -> None:
    """Puts a mesh built aside into p, in the frame that is current, without the faces whose middle nobody sees."""
    v = np.vstack(m.verts)
    for i, f in enumerate(m.faces):
        if seen(v[list(f)].mean(0)):
            k = list(range(len(f)))
            p.add(v[list(f)], [k], m.mats[i], m.tints[i], m.uvs[i], m.smooth[i])


def her_bed(p: Mesh) -> np.ndarray:
    """Made in a hurry: quilt pulled up, not straight, its corner thrown back. Gives how the quilt lies."""
    wide, long, top = 0.95, 1.92, 0.5
    x = wide / 2
    hard = frame(p, wide, long, "trim", WHITE)
    for z0, z1 in ((0.5, 0.56), (0.94, 1.0)):  # the head: rails, two fields between them
        p.bevel_box((-x - 0.005, -0.046, z0), (x + 0.005, -0.012, z1), 0.006, "trim", WHITE)
    for x0, x1 in ((-x, -0.035), (0.035, x)):
        front(p, x0, 0.56, x1, 0.94, -0.03, "trim", WHITE, field=True)
    p.bevel_box((-0.036, -0.044, 0.555), (0.036, -0.012, 0.945), 0.005, "trim", WHITE)
    soft = mattress(wide, long, 0.27, top)
    give(p, soft, lambda c: c[1] > -0.95 or c[2] < 0.36)
    # The sheet, where it shows
    under, rest = lay(lambda u, v: np.c_[-x - 0.09 + (wide + 0.18) * u, -0.98 + 0.90 * v, top + 0.03 + 0.02 * np.sin(u * 7 + v * 5)], 18, 15, bulk(soft), 1.045, seconds=1.6, stiff=0.3, rub=0.7, seed=3)
    show(p, *spare(under, rest, 12, 9), "trim", LINEN, thick=0.003, back=False, rim=False)
    # The quilt: squares of twelve centimetres, stitched round each
    edge = lambda u: -0.60 - 0.16 * u**2 + 0.03 * np.sin(u * 9)
    start = lambda u, v: np.c_[-x - 0.11 + (wide + 0.11 + 0.31) * u + 0.03 * v, (-long - 0.25) * (1 - v) + edge(u) * v, top + 0.075 + 0.03 * np.sin(u * 8 + v * 11) * np.sin(v * 7)]
    over, rest = lay(start, 22, 26, bulk(soft, hard, body(under)), 1.05, floor=0.0, seconds=2.2, stiff=0.3, rub=0.72, thick=0.011, seed=7)
    dyes = [srgb(k, "cloth_plain") for k in HORSES]

    def tone(i: int, j: int) -> Tint:
        a, b = i // 2, j // 2
        if (a + b) % 2:
            return dim(dyes[1], (1.0, 0.93, 1.04)[(a * 2 + b) % 3])
        return dim(dyes[(0, 2, 3, 0, 5, 2)[(a // 2 * 5 + b * 3 + a) % 6]], 1.0)
    show(p, over, rest, "cloth_plain", hue=tone, thick=0.012, sewn=2, puffed=0.0045, back=False)
    # Its upper edge turned over, the corner on the room's side further: lining, and a bound rim
    lip = over[-1]
    wide_ = 0.10 + 0.26 * np.clip(np.linspace(-0.3, 1, 23), 0, 1) ** 1.6
    lining = srgb("#c8b4a4", "cloth_plain")

    def turned(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q = np.stack([np.interp(u, np.linspace(0, 1, 23), lip[:, k]) for k in range(3)], -1)
        far = np.interp(u, np.linspace(0, 1, 23), wide_)
        t = (1 - v) * far
        q[:, 1] -= np.maximum(t - 0.035, 0) - 0.02 * np.sin(np.clip(t / 0.035, 0, 1) * math.pi)
        q[:, 0] -= np.clip(u - 0.6, 0, 1) * t * 0.9
        q[:, 2] += 0.045 * np.clip(t / 0.03, 0, 1) + 0.004
        return q
    back_, rest = lay(turned, 22, 6, bulk(soft, hard, body(over)), 1.03, lambda u, v: v > 1 - 1e-6, seconds=1.4, stiff=0.35, rub=0.7, thick=0.012, seed=9)
    show(p, back_, rest, "cloth_plain", hue=lambda i, j: dyes[2] if j == 0 else dim(lining, 1.0 if (i + j) % 3 else 0.95), thick=0.012, back=False)
    with at(p, (0.03, -0.30, top + 0.017), 7, pitch=3):
        x = plump(p, 0.64, 0.45, srgb("#dccfc8", "trim"), 0.125, 18, 12, (0.03, -0.02, 0.315, 0.24), 6, "trim", hem=srgb("#b88a90", "trim"))
        piped(p, x, "trim", srgb("#c49aa0", "trim"))
    return over


def window_side(a: Asset) -> np.ndarray:
    """The bed under the window, the curtains tied back so that the lawn sees in."""
    p = a.near
    with on(p, "S", -7.40, 0.18), at(p, (0, -0.098, 0)):
        rod(p, -0.86, 0.86, 2.115, srgb("#a87c34", "metal"))
        for s in (-1, 1):
            x0, x1 = sorted((s * 0.88, s * 0.30))
            drawn(p, x0, x1, 0.62, 2.115, CURTAIN, full=1.3, folds=5, seed=5 + s, tied=1.17, tie_to=s * 0.80, frill=0.035, cells_=(20, 6))
            t = np.linspace(0, 2 * math.pi, 9)  # the band of the same stuff, up to its hook
            p.tube(np.c_[s * 0.80 + 0.062 * np.cos(t), -0.03 + 0.045 * np.sin(t), 1.17 + 0.02 * np.cos(t) * s], 0.012, "curtain", 4, dim(CURTAIN, 0.75), caps=False)
            p.tube([(s * 0.86, 0.0, 1.19), (s * 0.89, 0.06, 1.2), (s * 0.89, 0.096, 1.2)], [0.006, 0.006, 0.013], "metal", 4, srgb("#a87c34", "metal"))
    with on(p, "W", -8.82, 0.725):
        lies = her_bed(p)
        a.solid_box(-0.5, -1.95, 0.5, 0, 0.6)
    return lies


def her_desk(p: Mesh, w: float, d: float, h: float) -> None:
    """Three drawers toward -x, two legs at the other end, its back at y 0; he built it, and she has drawn past the paper's edge."""
    p.bevel_box((-w / 2, -d, h - 0.026), (w / 2, 0, h), 0.006, "trim", WHITE)
    x0, x1 = -w / 2 + 0.02, -w / 2 + 0.4
    p.box((x0, -d + 0.03, 0.05), (x1, -0.015, h - 0.026), "trim", dim(WHITE, 0.94), skip="btkf")
    p.box((x0 + 0.02, -d + 0.05, 0.0), (x1 - 0.02, -0.05, 0.05), "trim", dim(WHITE, 0.5), skip="btk")
    rows = (0.05, 0.262, 0.474, h - 0.026)
    for a, b, c, e in ((x0, rows[0], x0 + 0.022, rows[3]), (x1 - 0.022, rows[0], x1, rows[3]), *((x0 + 0.022, z - 0.008 * (k > 0), x1 - 0.022, z + (0.02 if k < 1 else 0.008)) for k, z in enumerate(rows[:3])), (x0 + 0.022, rows[3] - 0.02, x1 - 0.022, rows[3])):
        quad(p, a, b, c, e, "trim", dim(WHITE, 0.98), -d + 0.03)
    for k in range(3):
        z0, z1 = rows[k] + (0.02 if k == 0 else 0.008), rows[k + 1] - (0.02 if k == 2 else 0.008)
        front(p, x0 + 0.022, z0, x1 - 0.022, z1, -d + 0.03, "trim", dim(WHITE, 1.03))
        knob(p, (x0 + x1) / 2, -d + 0.024, (z0 + z1) / 2, 0.015)
    for y in (-d + 0.055, -0.05):
        p.lathe([(0.013, 0), (0.017, 0.02), (0.019, h * 0.5), (0.021, h - 0.09), (0.021, h - 0.026)], "trim", 9, (w / 2 - 0.05, y, 0), WHITE)
    p.bevel_box((x1, -d + 0.045, h - 0.095), (w / 2 - 0.05, -d + 0.063, h - 0.026), 0.003, "trim", dim(WHITE, 0.95))
    for k, (x, y, yaw, long, hue) in enumerate(((0.05, -0.44, 20, 0.05, "#27386e"), (-0.12, -0.46, -30, 0.035, "#a8483a"), (0.3, -0.4, 70, 0.03, "#2c7a4a"))):  # felt pen that went over the edge
        with at(p, (x, y, h + 0.0004 + 0.0001 * k), yaw):
            level(p, -long / 2, -0.0012, long / 2, 0.0012, 0, "trim", dim(srgb(hue, "trim"), 1.6))


HER_CHAIR = (-6.77, 1.66, 0)


def desk_side(a: Asset) -> None:
    p = a.near
    with on(p, "E", -6.10, 1.80):
        her_desk(p, 1.12, 0.5, 0.72)
        a.solid_box(-0.56, -0.5, 0.56, 0, 0.9)
        with at(p, (0.41, -0.15, 0.72)):
            lamp(a, "girl", srgb("#d8d2c2", "glaze"), 0.5, 0.28, hue="#ff9a90")
    with at(p, HER_CHAIR, 80):  # half under the desk, turned a little: somebody got up in a hurry
        put(p, borrow("chair"))
        a.solid_box(-0.19, -0.18, 0.19, 0.22, 0.95)
    cable(p, [(-6.205, 2.0, 0.76), (-6.15, 1.99, 0.7265), (-6.108, 1.985, 0.727), (-6.104, 1.98, 0.70)], 0.0028, srgb("#17171a", "plastic"))  # behind the desk
    # What burns or hums has its flex over the desk's back edge and down to the socket beside it
    wired(p, "E", -6.10, 1.2, [(-6.235, 1.34, 0.728), (-6.16, 1.26, 0.7265), (-6.112, 1.225, 0.722), (-6.106, 1.222, 0.55), (-6.112, 1.206, 0.4)])
    wired(p, "E", -6.10, 1.2, [(-6.104, 1.55, 0.36), (-6.106, 1.32, 0.31), (-6.112, 1.25, 0.25), (-6.12, 1.206, 0.235)], upper=False, tint=srgb("#17171a", "plastic"))


STORY: tuple[dict, ...] = (
    {"house": (0.32, 0.34), "moon": (0.8, 0.78, 0.09)},
    {"house": (0.28, 0.34), "moon": (0.82, 0.76, 0.1), "man": (0.68, 0.1, 0.5)},
    {"house": (0.2, 0.28), "moon": (0.82, 0.74, 0.11), "man": (0.56, 0.08, 0.52), "step": 1},
    {"house": (0.1, 0.2), "moon": (0.8, 0.72, 0.13), "man": (0.52, 0.08, 0.56), "step": -1, "tracks": (0.12, 0.4)},
    {"moon": (0.66, 0.62, 0.24), "man": (0.26, 0.1, 0.36), "step": 1, "tracks": (0.0, 0.18), "hill": 0.22},
    {"moon": (0.7, 0.74, 0.17), "ladder": (0.62, 0.66), "tracks": (0.0, 0.56), "man": (0.3, 0.08, 0.4), "step": -1},
    {"moon": (0.66, 0.74, 0.18), "ladder": (0.6, 0.66), "tracks": (0.0, 0.55), "man": (0.6, 0.42, 0.3), "step": 1},
    {"moon": (0.66, 0.74, 0.18), "ladder": (0.6, 0.66), "tracks": (0.0, 0.55), "step": 1, "house": (0.12, 0.16)},
)
"""What she means to film: a snowman who gets up and walks. The ninth sheet is still white."""


def storyboard(p: Mesh, rng: np.random.Generator) -> None:
    """Over her desk, a pin through each, in rows that began straight."""
    w, h = 0.2, 0.148
    for i in range(9):
        x, z = -0.44 + 0.218 * (i % 4) + (0.02 if i > 7 else 0), 0.36 - 0.172 * (i // 4)
        off = (2.2, 3.4, 1.6, 4.4, 2.8, 1.8, 3.8, 2.4, 6.0)[i]  # paper that has hung a while stands off at its foot
        with at(p, (x + float(rng.uniform(-0.004, 0.004)), -0.0015 - h / 2 * math.sin(math.radians(off)), z), pitch=-off, roll=float(rng.uniform(-2.6, 2.6)) if i < 8 else 8):
            cel(p, w, h, **(STORY[i] if i < 8 else {"blank": True}))
            with at(p, (0.0, -0.004, h / 2 - 0.009), pitch=90):  # its pin
                disc(p, (0, 0, 0.004), 0.0048, "plastic", srgb(("#c02a28", "#d8b020", "#2a62a8", "#e8e4d8")[i % 4], "plastic"), 6)


def snowman(p: Mesh, k: float = 1.0, legs: int = 0, head: bool = True) -> None:
    """Of modelling clay, a finger long, with matches for arms: one for every step he takes."""
    coal = srgb("#1c1a1e", "plastic")
    with at(p, scale=k):
        up = 0.022 if legs else 0
        for s in (-1, 1) if legs else ():
            p.tube([(s * 0.008, 0, 0.03), (s * 0.009, -0.004 - s * legs * 0.006, 0.014), (s * 0.009, -s * legs * 0.012, 0.004)], 0.0035, "wood_raw", 4, (0.5, 0.36, 0.22, 0), caps=False)
            ball(p, (s * 0.009, -s * legs * 0.012 - 0.004, 0.005), 0.0068, "plastic", coal, 5, 2, 0.7)
        for r, z in ((0.022, 0.019), (0.016, 0.047), *(((0.012, 0.068),) if head else ())):
            ball(p, (0, 0, z + up), r, "plastic", CLAY, 7, 4, 0.94)
        for s in (-1, 1):
            p.tube([(s * 0.013, 0, 0.05 + up), (s * 0.034, -0.004, 0.058 + up + s * legs * 0.006)], 0.0012, "wood_raw", 3, (0.4, 0.28, 0.18, 0))
        if head:
            p.lathe([(0.0145, 0.077 + up), (0.0145, 0.079 + up), (0.0095, 0.0795 + up), (0.009, 0.094 + up), (0.0004, 0.0945 + up)], "plastic", 8, tint=coal)
            p.tube([(0, -0.011, 0.069 + up), (0, -0.024, 0.068 + up)], [0.003, 0.0006], "plastic", 5, srgb("#d8701c", "plastic"))
            for s in (-1, 1):
                ball(p, (s * 0.0045, -0.0108, 0.0735 + up), 0.0016, "plastic", coal, 3, 2)


def fir(p: Mesh, tall: float, hue: str) -> None:
    """A tree of folded paper: four wings standing on a crease."""
    for k in range(4):
        with at(p, yaw=90 * k + 20):
            r = tall * 0.36
            edge = [(0, 0, 0.1 * tall), (r, 0, 0.1 * tall), (r * 0.5, 0, 0.42 * tall), (r * 0.72, 0, 0.42 * tall), (r * 0.26, 0, 0.72 * tall), (r * 0.42, 0, 0.72 * tall), (0, 0, tall)]
            t = dim(ink(hue), (1.0, 0.72, 1.2, 0.85)[k])
            p.poly([(x, -0.0004, z) for x, _, z in edge], "paper", t)
            p.poly([(x, 0.0004, z) for x, _, z in edge[::-1]], "paper", dim(t, 0.8))
    p.tube([(0, 0, 0), (0, 0, 0.14 * tall)], 0.004, "paper", 4, ink("#6a4a2c"), caps=False)


def stage(a: Asset, rng: np.random.Generator) -> None:
    """The half-done thing: a carton on its side, painted into a night, and in it what she films one step at a time. Back to the wall at y 0, open toward -y."""
    p = a.near
    w, d, h, t = 0.56, 0.32, 0.38, 0.005
    card, x, b = (0.82, 0.55, 0.3, 0), w / 2, w / 2 - t
    p.box((-x, -d, 0), (x, 0, h), "paper", card, skip="fkbt")
    lid = -0.15  # the front half of its upper side is cut away, to look and film down into it
    level(p, -x, lid, x, 0, h, "paper", card)
    deep, high, low = ink("#141c44"), ink("#1d2a62"), ink("#4a5a98")
    p.add(np.array([(-b, -t, t), (b, -t, t), (b, -t, 0.17), (-b, -t, 0.17), (b, -t, h - t), (-b, -t, h - t)]), [(0, 1, 2, 3), (3, 2, 4, 5)], "paper", np.array([low, low, high, high, deep, deep]))
    p.add(np.array([(-b, -d, t), (-b, -t, t), (-b, -t, h - t), (-b, -d, h - t)]), [range(4)], "paper", np.array([low, low, deep, deep]))
    p.add(np.array([(b, -t, t), (b, -d, t), (b, -d, h - t), (b, -t, h - t)]), [range(4)], "paper", np.array([low, low, deep, deep]))
    p.poly([(-b, lid, h - t), (-b, -t, h - t), (b, -t, h - t), (b, lid, h - t)], "paper", deep)
    for x0, x1, z0, z1 in ((-x, -b, 0, h), (b, x, 0, h), (-b, b, h - t, h)):  # the board's own edge
        quad(p, x0, z0, x1, z1, "paper", dim(card, 1.15), -d if x1 - x0 < 0.1 else lid)
    for x0, x1 in ((-x, -b), (b, x)):
        level(p, x0, -d, x1, lid, h, "paper", dim(card, 1.15))
    for s in (-1, 1):  # side flaps thrown wide and painted for curtains
        with at(p, (s * x, -d, 0), s * 62):
            q = [(0, 0, 0.004), (s * 0.17, 0, 0.004), (s * 0.17, 0, h - 0.004), (0, 0, h)][::s]
            p.poly([(u, -0.001, z) for u, _, z in q], "paper", ink("#9a2420"))
            p.poly([(u, 0.003, z) for u, _, z in q[::-1]], "paper", card)
            for k in range(3):
                u = s * (0.03 + 0.052 * k)
                p.poly([(u, -0.0016, 0.006), (u + 0.014, -0.0016, 0.006), (u + 0.01, -0.0016, h - 0.006), (u, -0.0016, h - 0.006)], "paper", ink("#6a1414"))
    # Snow: cotton wool over the floor and out onto the flap that lies on the carpet
    p.grid(lambda u, v: np.c_[-b + 2 * b * u, -d - 0.13 + (d + 0.125) * v, 0.007 + 0.009 * (1 + np.sin(u * 8 + 1) * np.sin(v * 5 + 1)) * (v > 0.05) + 0.05 * np.clip(v - 0.55, 0, 1) * (1 + np.sin(u * 5 + 2))], 9, 7, "wool", (0.9, 0.9, 0.88, 0))
    for _ in range(17):  # stars dabbed on
        u, z, r = float(rng.uniform(-b + 0.02, b - 0.02)), float(rng.uniform(0.2, h - 0.03)), float(rng.uniform(0.003, 0.007))
        p.poly([(u - r, -t - 0.001, z), (u, -t - 0.001, z - r), (u + r, -t - 0.001, z), (u, -t - 0.001, z + r)], "paper", ink("#f0dc88"))
    moon = (0.13, -0.10, 0.285)
    with at(p, moon, -8):  # a moon and two stars of card, on thread
        disc_ = [(0.036 * math.cos(q), 0.036 * math.sin(q)) for q in np.arange(14) / 14 * 2 * math.pi]
        p.poly([(u, 0, z) for u, z in disc_], "paper", ink("#f0d868"))
        p.poly([(u, 0.001, z) for u, z in disc_[::-1]], "paper", ink("#c8a848"))
        for u, z, r in ((-0.012, 0.01, 0.007), (0.012, -0.012, 0.009), (0.006, 0.018, 0.004)):
            p.poly([(u + r * math.cos(q), -0.0008, z + r * math.sin(q)) for q in np.arange(7) * 0.898], "paper", ink("#d0b04c"))
    p.tube([(0.13, -0.1, 0.32), (0.13, -0.1, h - t)], 0.0005, "plastic", 3, srgb("#d8d4c8", "plastic"), caps=False)
    for u, y, z, r in ((-0.17, -0.12, 0.3, 0.016), (0.02, -0.135, 0.32, 0.012), (-0.06, -0.08, 0.265, 0.011)):
        with at(p, (u, y, z), 14 * math.sin(u * 40)):
            star(p, r, "paper", ink("#f0d868"), 0.004)
        p.tube([(u, y, z + r), (u, y, h - t)], 0.0005, "plastic", 3, srgb("#d8d4c8", "plastic"), caps=False)
    for u, y, tall, hue in ((-0.23, -0.07, 0.17, "#2c5a3a"), (-0.17, -0.14, 0.13, "#3a6e44"), (0.235, -0.12, 0.15, "#2c5a3a"), (0.18, -0.055, 0.12, "#24503a")):
        with at(p, (u, y, 0.018), 40 * u):
            fir(p, tall, hue)
    with at(p, (-0.055, -0.075, 0.03), 9):  # the house, a matchbox in paint, one window cut through
        p.box((-0.05, -0.028, 0), (0.05, 0.028, 0.045), "paper", ink("#a8483a"), skip="b")
        p.add(np.array([(-0.058, -0.036, 0.042), (0.058, -0.036, 0.042), (0.058, 0.036, 0.042), (-0.058, 0.036, 0.042), (-0.058, 0, 0.072), (0.058, 0, 0.072)]), [(0, 1, 5, 4), (2, 3, 4, 5), (3, 0, 4), (1, 2, 5)], "paper", ink("#e8e4da"))
        for u in (-0.036, 0.024):
            quad(p, u, 0.014, u + 0.016, 0.03, "paper", ink("#f4d058"), -0.0286)
        quad(p, -0.007, 0, 0.009, 0.03, "paper", ink("#2a2430"), -0.0286)
    for u, y, yaw, legs in ((0.075, -0.235, 62, 1), (0.165, -0.3, 40, -1)):
        with at(p, (u, y, 0.016), yaw):
            snowman(p, 1.15, legs)
    for k in range(7):  # where he has been
        u = -0.02 + 0.014 * k
        p.poly([(u + r_ * 0.006, -0.155 - 0.0125 * k + (0.008 if k % 2 else 0) + s_ * 0.004, 0.0235) for r_, s_ in ((-1, 0), (0, -1), (1, 0), (0, 1))], "wool", (0.42, 0.44, 0.52, 0))


def beside_stage(a: Asset, rng: np.random.Generator) -> None:
    """In the stage's own frame: what lies on the carpet before it."""
    p = a.near
    with at(p, (-0.02, -0.63, 0.003), 14):  # he for the next step: no head yet, one arm, on a sheet of newspaper
        level(p, -0.13, -0.1, 0.13, 0.1, 0, "paper", ink("#b8b2a2"))
        for k in range(5):
            level(p, -0.11, 0.07 - 0.034 * k, 0.0 if k % 2 else 0.11, 0.082 - 0.034 * k, 0.0004, "paper", ink("#8a857a"))
        with at(p, (-0.02, 0.03, 0.026), 34), at(p, pitch=82):
            snowman(p, 1.2, 0, head=False)
        ball(p, (0.065, 0.012, 0.0135), 0.0142, "plastic", CLAY, 7, 4)
        ball(p, (0.069, -0.001, 0.018), 0.0019, "plastic", srgb("#1c1a1e", "plastic"), 4, 2)
        for x, y, r, hue in ((-0.085, -0.045, 0.024, "#e8e4da"), (-0.045, -0.066, 0.011, "#d8701c"), (0.09, 0.055, 0.013, "#1c1a1e")):
            ball(p, (x, y, r * 0.6), r, "plastic", srgb(hue, "plastic"), 6, 3, 0.62)
        for k in range(4):  # matches, for arms
            p.tube([(0.03 + 0.012 * k, -0.07, 0.003), (0.05 + 0.009 * k, -0.034 + 0.004 * k, 0.003)], 0.0013, "wood_raw", 3, (0.62, 0.46, 0.3, 0))
    # Her torch, lying where it lights him from the side
    with at(p, (0.31, -0.74, 0.031), 207):
        with at(p, pitch=90):  # its axis along -y, the lens in front
            p.lathe([(0.017, -0.17), (0.0185, -0.165), (0.0185, -0.03), (0.021, -0.02), (0.031, 0.018), (0.031, 0.036), (0.027, 0.037), (0.024, 0.03)], "plastic", 10, tint=srgb("#b82a24", "plastic"))
            p.lathe([(0.0315, 0.02), (0.0322, 0.024), (0.0322, 0.034), (0.0315, 0.036)], "chrome", 10)
            disc(p, (0, 0, -0.17), 0.017, "plastic", srgb("#701814", "plastic"), 10)
            p.lathe([(0.024, 0.031), (0.012, 0.033), (0.0004, 0.034)], "lit", 10, tint=glow("#ffe0a0", 6.5))
        p.bevel_box((-0.006, 0.06, 0.016), (0.006, 0.085, 0.024), 0.003, "plastic", srgb("#1c1c20", "plastic"))
    a.lamp("figure", (0.15, -0.41, 0.11), 0.03, (1, 0.62, 0.28), 0.02, "girl")  # where its beam comes down, so that the set has the light and not the carpet
    # The clapper: cardboard, blacking, a brad for its hinge
    with at(p, (-0.33, -0.66, 0.004), -26):
        black, chalk = ink("#1e1d22"), ink("#e8e4d8")
        for y0, y1, turn in ((0.0, 0.17, 0), (0.0, 0.034, 21)):
            with at(p, (-0.12, 0.172 if turn else 0, 0.0005 if not turn else 0.006), turn):
                p.box((0, y0, 0), (0.24, y1, 0.005), "paper", black, skip="b")
                z, (e, f) = 0.0056, ((0.136, 0.17) if not turn else (0.0, 0.034))
                for k in range(5):
                    u = 0.012 + 0.046 * k
                    s = 0.018 if turn else -0.018
                    p.poly([(u + 0.004, e + 0.002, z), (u + 0.026, e + 0.002, z), (u + 0.026 + s * 0.6, f - 0.002, z), (u + 0.004 + s * 0.6, f - 0.002, z)], "paper", chalk)
        for z in (0.09, 0.045):
            level(p, -0.108, z, 0.108, z + 0.0025, 0.0062, "paper", chalk)
        level(p, 0.0, 0.0475, 0.0025, 0.09, 0.0062, "paper", chalk)
        for q in ([(-0.075, 0.08), (-0.035, 0.08), (-0.06, 0.05)], [(0.045, 0.074), (0.055, 0.082), (0.055, 0.052)]):  # take 7, picture 1
            for (x0, y0), (x1, y1) in pairwise(q):
                n = np.array([-(y1 - y0), x1 - x0]) / math.hypot(x1 - x0, y1 - y0) * 0.0018
                p.poly([(x0 - n[0], y0 - n[1], 0.0064), (x1 - n[0], y1 - n[1], 0.0064), (x1 + n[0], y1 + n[1], 0.0064), (x0 + n[0], y0 + n[1], 0.0064)][::-1], "paper", chalk)
        ball(p, (-0.112, 0.178, 0.012), 0.005, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    for k in range(11):  # snippets
        x, y, q = float(rng.uniform(-0.3, 0.12)), float(rng.uniform(-0.52, -0.46)) - 0.3 * (k % 3 == 0), float(rng.uniform(0, 6))
        r = float(rng.uniform(0.006, 0.014))
        p.poly([(x + r * math.cos(q + e), y + r * math.sin(q + e), 0.0035 + 0.0004 * k) for e in (0, 1.9, 4.0)], "paper", ink(("#2c5a3a", "#27386e", "#f0d868", "#a8483a")[k % 4]))


def recorder(p: Mesh) -> None:
    """The one she got for her birthday: two speakers, a flap for the cassette, five keys, a handle."""
    grey, dark = srgb("#6e7078", "plastic"), srgb("#1b1b1f", "plastic")
    w, d, h = 0.17, 0.05, 0.155
    p.bevel_box((-w, -d, 0.004), (w, d, h), 0.011, "plastic", grey)
    p.bevel_box((-w + 0.012, -d - 0.003, 0.014), (w - 0.012, -d + 0.01, h - 0.03), 0.003, "plastic", dark)
    for s in (-1, 1):
        with at(p, (s * 0.103, -d - 0.003, 0.067), pitch=90):
            p.lathe([(0.049, 0), (0.048, 0.005), (0.042, 0.002)], "chrome", 12, tint=srgb("#8a8c92", "chrome"))
            p.lathe([(0.042, 0.0016), (0.0004, 0.0036)], "metal", 12, tint=(0.06, 0.06, 0.065, 0))
            for r in (0.015, 0.03):  # the grille's rings
                p.lathe([(r + 0.0015, 0.0034), (r - 0.0015, 0.0044)], "metal", 12, tint=(0.24, 0.24, 0.25, 0))
    p.bevel_box((-0.046, -d - 0.007, 0.03), (0.046, -d, 0.098), 0.003, "plastic", dim(grey, 0.8))
    quad(p, -0.036, 0.046, 0.036, 0.086, "glass_dark", PLAIN, -d - 0.0074)
    for k in range(5):
        x = -0.042 + 0.0175 * k
        p.box((x, -d - 0.009, 0.0165), (x + 0.0145, -d, 0.027), "plastic", srgb("#b03028" if k == 4 else "#b8b8b4", "plastic"), skip="kb")
    quad(p, -w + 0.02, h - 0.025, w - 0.06, h - 0.012, "plastic", srgb("#d8d4c4", "plastic"), -d - 0.0006)
    for k in range(9):
        quad(p, -w + 0.03 + 0.024 * k, h - 0.022, -w + 0.0312 + 0.024 * k, h - 0.0155, "paper", ink("#1c1a1e"), -d - 0.001)
    quad(p, -0.02, h - 0.025, -0.0185, h - 0.012, "plastic", srgb("#c03020", "plastic"), -d - 0.0012)
    for k in (0, 1):
        knob(p, w - 0.022 - 0.025 * k, -d, h - 0.0185, 0.0085, srgb("#c8c8c4", "plastic"), "plastic", 8)
    p.tube([(-w + 0.012, 0.01, h - 0.02), (-w + 0.012, 0.012, h + 0.03), (-w + 0.03, 0.013, h + 0.042), (w - 0.03, 0.013, h + 0.042), (w - 0.012, 0.012, h + 0.03), (w - 0.012, 0.01, h - 0.02)], [0.006, 0.006, 0.008, 0.008, 0.006, 0.006], "plastic", 6, dim(grey, 0.9), caps=False)
    p.tube([(-w + 0.04, d - 0.01, h), (-w - 0.03, d + 0.01, h + 0.2)], [0.0022, 0.0014], "chrome", 4)


def lump(p: Mesh, c: Sequence[float], r: Sequence[float], tint: Tint, sides: int = 8, rings: int = 5, roll: float = 0, pitch: float = 0, yaw: float = 0, seed: float = 0, mat: str = "wool") -> None:
    """One stuffed part of a toy: middle, three half axes, not quite even."""
    u, v = np.meshgrid(np.arange(sides + 1) / sides * 2 * math.pi, np.linspace(0, math.pi, rings + 1))
    k = 1 + 0.025 * np.sin(u * 3 + seed) * np.sin(v * 4) + 0.02 * np.sin(u * 5 + v * 6 + seed * 2)
    q = np.stack([np.maximum(np.sin(v), 1e-3) * np.cos(u) * r[0] * k, np.maximum(np.sin(v), 1e-3) * np.sin(u) * r[1] * k, -np.cos(v) * r[2] * k], -1).reshape(-1, 3)
    with at(p, c, yaw, pitch, roll):
        n = sides + 1
        p.add(q, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(rings) for i in range(sides)], mat, tint, np.stack([u * r[0], v * r[2]], -1).reshape(-1, 2), smooth=True)


def teddy(p: Mesh) -> None:
    """A foot tall, loved: worn bald on his muzzle, one ear lower, his front to -y; sits on z 0."""
    fur, pale, dark = srgb("#7a5230", "wool"), srgb("#b89468", "wool"), srgb("#17130f", "plastic")
    lump(p, (0, 0.005, 0.078), (0.062, 0.054, 0.08), fur, 10, 6, seed=1)
    lump(p, (0, -0.008, 0.205), (0.058, 0.052, 0.052), fur, 10, 6, seed=2)
    lump(p, (0, -0.052, 0.192), (0.026, 0.024, 0.02), pale, 8, 4, seed=3)
    ball(p, (0, -0.0755, 0.199), 0.0075, "plastic", dark, 8, 4, 0.75)
    p.tube([(0, -0.076, 0.193), (0, -0.0755, 0.184), (-0.008, -0.0735, 0.179)], 0.0011, "plastic", 3, dark, caps=False)
    p.tube([(0, -0.0755, 0.184), (0.008, -0.0735, 0.179)], 0.0011, "plastic", 3, dark, caps=False)
    for s in (-1, 1):
        ball(p, (s * 0.0215, -0.0535, 0.2165), 0.0058, "plastic", dark, 8, 4)
        lump(p, (s * 0.046, -0.002, 0.25 - 0.006 * (s > 0)), (0.021, 0.011, 0.021), fur, 7, 4, s * 24, seed=4 + s)
        lump(p, (s * 0.0455, -0.0105, 0.2485 - 0.006 * (s > 0)), (0.0135, 0.005, 0.0135), pale, 6, 3, s * 24)
        lump(p, (s * 0.071, -0.022, 0.108), (0.022, 0.023, 0.053), fur, 7, 5, -s * 28, -38, seed=6 + s)
        lump(p, (s * 0.05, -0.078, 0.027), (0.027, 0.062, 0.028), fur, 7, 5, 0, 0, s * 20, seed=8 + s)
        lump(p, (s * 0.073, -0.141, 0.034), (0.024, 0.0095, 0.03), pale, 7, 4, 0, 0, s * 20)


def printed(p: Mesh, w: float, h: float, kind: str, loose: tuple[float, float, float, float], rng: np.random.Generator) -> None:
    """A poster with a white border: a planet with its rings, a horse in the evening (prints.WARES). On putty and tape for years: its corners curl."""
    off = pinned(p, w, h, (0.93, 0.9, 0.82, 0), loose, 0.006)
    covered(p, "wares", kind, w, h, lambda u, v: np.c_[(u - 0.5) * w, -off((u - 0.5) * w, (v - 0.5) * h) - 0.0006, (v - 0.5) * h], 7, 7)


def desk_things(a: Asset, rng: np.random.Generator) -> None:
    p, top = a.near, 0.72
    with on(p, "E", -6.10, 1.80):
        for i in range(6):  # the walk, one step to a sheet; the last is only in pencil
            with at(p, (-0.47 + 0.135 * i, -0.385 + 0.006 * math.sin(i * 2.1), top + 0.0012 + 0.0004 * i), 3 * math.sin(i * 1.7)), flatly(p, 0, 0, 0):
                cel(p, 0.122, 0.092, man=(0.22 + 0.11 * i, 0.12, 0.62), step=(1, -1)[i % 2], moon=(0.86, 0.8, 0.09), hill=0.26, bare=i == 5)
        with at(p, (0.215, -0.33, top + 0.004), 63):
            pencil(p, 0, 0, 0, "#c8a020", 0.14, 0.001)
        for x, y, yaw, hue, long in ((-0.05, -0.27, 12, "#27386e", 0.13), (0.03, -0.255, -31, "#a8483a", 0.1), (0.13, -0.24, 74, "#2c7a4a", 0.12), (-0.12, -0.28, -8, "#e8c84a", 0.085)):
            pencil(p, x, y, yaw, hue, long, top + 0.004)
        with at(p, (0.2, -0.12, top)):  # a tin that held beans
            p.lathe([(0.034, 0), (0.034, 0.1), (0.031, 0.1), (0.031, 0.02)], "chrome", 16)
            for k in range(6):
                q, r = k * 2.4, 0.02
                p.tube([(r * 0.5 * math.cos(q), r * 0.5 * math.sin(q), 0.01), (r * 1.5 * math.cos(q), r * 1.5 * math.sin(q), 0.135 + 0.016 * (k % 3)), (r * 1.62 * math.cos(q), r * 1.62 * math.sin(q), 0.15 + 0.016 * (k % 3))], [0.0036, 0.0036, 0.0006], "paint", 5,
                       srgb(("#a8483a", "#27386e", "#d8b030", "#2c7a4a", "#6a3a78", "#c86a24", "#d8d0bc")[k]))
        with at(p, (-0.31, -0.12, top), 6):  # the recorder: she makes the sound of steps with it
            recorder(p)
        for k, (x, y, yaw) in enumerate(((-0.045, -0.15, 20), (-0.03, -0.14, -7))):  # cassettes
            with at(p, (x, y, top + 0.0165 * k), yaw):
                p.box((-0.054, -0.035, 0), (0.054, 0.035, 0.016), "plastic", srgb(("#2a2a30", "#c8c0b0")[k], "plastic"), skip="b")
                level(p, -0.046, -0.008, 0.046, 0.03, 0.0165, "paper", ink(("#e8d8a0", "#a83a34")[k]))
                level(p, -0.02, -0.002, 0.02, 0.012, 0.0169, "paper", ink("#2a2620"))
        with at(p, (0.11, -0.27, 0)):  # what did not come out right
            p.lathe([(0.1, 0.0), (0.13, 0.28), (0.122, 0.28), (0.095, 0.02)], "metal", 9, tint=srgb("#5a7a94", "metal"))
            for k in range(2):
                with at(p, (0.045 * math.cos(k * 2.1), 0.045 * math.sin(k * 2.1), 0.17 + 0.03 * k), 40 * k):
                    crumple(p, 0.055, (0.95, 0.92, 0.84, 0), k + 3)
    with at(p, HER_CHAIR, 80):  # her clothes of today: the jumper put round the chair's shoulders, corduroys on its seat
        t, band = srgb("#668a70", "wool"), (0.8, 0.77, 0.7, 0)
        skin = over_chair(p, "wool", t, half=0.218, top=0.995, low=0.56, y=0.228, lean=0.09, thick=0.037, seed=2, cuff=dim(t, 0.8), sleeves=0.4, n=24, tone=lambda i, j: band if j in (5, 7) else dim(t, 0.8) if j in (0, 13) else t)
        p.tube([tuple(q) for q in skin[0]], 0.009, "wool", 6, dim(t, 0.8), caps=False)  # its collar, knitted two and two
        with at(p, (0.0, -0.045, 0.468), 9):
            blue = srgb("#3a5078", "cloth_plain")
            pressed(p, 0.3, 0.27, 4, 0.015, "cloth_plain", blue, seed=4, wob=0.006, hem=dim(blue, 0.85))
            # one leg has slid off and hangs
            x, rest = lay(lambda u, v: np.c_[-0.13 + 0.12 * u + 0.02 * v, -0.37 + 0.40 * v, 0.079 + 0 * u], 4, 10, None, 1.0, lambda u, v: v > 0.55, floor=-0.465, seconds=1.0, stiff=0.3, seed=4)
            show(p, x, rest, "cloth_plain", dim(blue, 1.1), thick=0.012)


def on_bed(p: Mesh, rng: np.random.Generator, lies: np.ndarray) -> None:
    on_quilt = lambda x, y: height(lies, y - 0.725, -8.82 - x)
    with at(p, (-7.98, 0.80, on_quilt(-7.98, 0.80) + 0.002), 158):  # he looks down at the stage; the camera round his neck is of paper
        teddy(p)
        with at(p, (0.0, -0.082, 0.135), pitch=-10):
            p.box((-0.036, -0.03, -0.024), (0.036, 0, 0.024), "paper", ink("#26262c"))
            quad(p, -0.03, 0.008, 0.03, 0.018, "paper", ink("#d8d2c0"), -0.0306)
            with at(p, (0, -0.03, -0.004), pitch=90):
                p.lathe([(0.015, 0), (0.015, 0.024), (0.011, 0.024), (0.0004, 0.014)], "paper", 9, tint=ink("#5a5a64"))
            p.box((0.012, -0.022, 0.024), (0.028, -0.008, 0.031), "paper", ink("#b83028"), skip="b")
        for s in (-1, 1):
            p.tube([(s * 0.036, -0.09, 0.15), (s * 0.05, -0.055, 0.205), (s * 0.05, 0.0, 0.218), (0, 0.048, 0.22)], 0.0022, "wool", 3, srgb("#d8d0bc", "wool"), caps=False)
    under = lambda x, y, r=0.1: max(on_quilt(x + a, y + b) for a in (-r, 0, r) for b in (-r, 0, r)) + 0.009
    with at(p, (-7.16, 0.60, under(-7.16, 0.60)), 24):  # the shoebox with everything that matters
        t, w, d, h = ink("#9a6a7a"), 0.16, 0.095, 0.1
        p.box((-w, -d, 0), (w, d, h), "paper", t, skip="bt")
        p.box((w - 0.003, -d + 0.003, 0.006), (-w + 0.003, d - 0.003, h), "paper", ink("#c8bca4"), skip="t")
        for k in range(6):  # shells, a pebble
            ball(p, (-0.11 + 0.034 * (k % 3), -0.045 + 0.05 * (k // 3), 0.045), 0.017, "trim", srgb(("#d8b8a0", "#8a8e94", "#e0d4c0", "#c89a7a", "#6a7a6a", "#d8c8b0")[k], "trim"), 9, 5, 0.7)
        p.lathe([(0.028, 0.04), (0.028, 0.052)], "chrome", 9, (0.02, -0.03, 0))  # a coin somebody laid on the rails
        disc(p, (0.02, -0.03, 0.052), 0.028, "chrome", srgb("#b08a50", "chrome"), 9)
        with at(p, (0.085, 0.02, 0.06), 70, pitch=16), flatly(p, 0, 0, 0):
            hang(p, "wares", "reindeer", 0.1, 0.077, 0)
        p.poly([(0.05, -0.075, 0.07), (0.16, -0.06, 0.115), (0.13, -0.045, 0.11), (0.06, -0.066, 0.072)], "paper", ink("#40506a"))  # a jay's feather
    with at(p, (-7.235, 0.885, under(-7.235, 0.885)), 41):  # its lid, laid by
        p.bevel_box((-w - 0.004, -d - 0.004, 0), (w + 0.004, d + 0.004, 0.026), 0.0015, "paper", dim(t, 1.15))
        with flatly(p, -0.03, 0.0, 0.0268):
            star(p, 0.045, "paper", ink("#e8c84a"))


def dolls_house(p: Mesh) -> None:
    """He made it for her out of what was left of the floor: this house, open at the front, down to the ladder."""
    w, d, h, wall = 0.33, 0.24, 0.15, ink("#b8a888")
    p.box((-w - 0.02, -d - 0.05, 0), (w + 0.02, 0, 0.012), "wood_raw", (0.5, 0.42, 0.32, 0), skip="b")
    p.box((-w, -d, 0.012), (w, -0.01, h), "paint", wall, skip="fbt")
    level(p, -w, -d, w, -0.01, 0.0128, "oak", (0.45, 0.36, 0.28, 0))
    walls = (-w, -0.1, 0.12, w)
    for k, hue in enumerate(("#8a80a8", "#a8a07c", "#8a9a7a")):  # papered inside
        x0, x1 = walls[k], walls[k + 1]
        quad(p, x0 + 0.002, 0.0128, x1 - 0.002, h, "paper", ink(hue), -0.0106)
        for x, s in ((x0 + 0.002, 1), (x1 - 0.002, -1)):
            p.poly([(x, -d, 0.0128), (x, -0.0106, 0.0128), (x, -0.0106, h), (x, -d, h)][::s], "paper", dim(ink(hue), 0.85))
        quad(p, (x0 + x1) / 2 - 0.025, 0.07, (x0 + x1) / 2 + 0.025, 0.115, "paper", ink("#26304a"), -0.0112)
    for x in walls:
        quad(p, x - 0.003, 0.012, x + 0.003, h, "paint", (0.9, 0.86, 0.78, 0), -d - 0.0004)
    y0, y1, ridge = -d - 0.025, 0.0, (-0.125, h + 0.085)
    # The roof lifts off in halves: the right one of the front is off, to play; over the first room it is on
    x0, x1, off, slate = -w - 0.025, w + 0.025, -0.1, np.array([srgb("#4a4644")] * 5 + [srgb("#68605a")] * 3)
    p.add(np.array([(x0, y0, h), (off, y0, h), (off, y1, h), (x0, y1, h), (x1, y1, h), (x0, *ridge), (off, *ridge), (x1, *ridge)]), [(0, 1, 6, 5), (4, 3, 5, 7), (3, 0, 5)], "paint", slate)
    p.add(np.array([(off, y1, h), (x1, y1, h), (x1, ridge[0], ridge[1]), (off, ridge[0], ridge[1])]) - (0, 0.004, 0.004), [(0, 1, 2, 3)], "wood_raw", (0.6, 0.48, 0.34, 0))
    p.add(np.array([(off + 0.001, y0, h), (off + 0.001, y1, h), (off + 0.001, *ridge)]), [(0, 1, 2)], "wood_raw", (0.6, 0.48, 0.34, 0))
    p.box((0.1, -0.1, h + 0.05), (0.14, -0.06, h + 0.12), "paint", srgb("#8a4438"), skip="b")
    for x0, x1, yy, z, hue in ((-0.31, -0.2, -0.07, 0.045, "#b06a78"), (-0.31, -0.285, -0.07, 0.07, "#d8d0bc"), (-0.02, 0.09, -0.06, 0.05, "#5a86a0"), (-0.02, 0.09, -0.03, 0.08, "#4a7088"), (0.19, 0.28, -0.1, 0.055, "#e0d4b4")):
        p.box((x0, yy - 0.05, 0.0128), (x1, yy, z), "paint", srgb(hue), skip="b")
    p.lathe([(0.025, 0.025), (0.0004, 0.095)], "paint", 6, (-0.06, -0.17, 0), srgb("#2c5a3a"))
    for x, hue in ((0.02, "#a83a34"), (0.05, "#3a6a9a")):  # two of the four stand in the room, the others are who knows where
        p.lathe([(0.008, 0.0128), (0.005, 0.04), (0.0004, 0.041)], "paint", 6, (x, -0.17, 0), srgb(hue))
        ball(p, (x, -0.17, 0.047), 0.0068, "paint", srgb("#c49676"), 5, 3)
    with at(p, (-0.19, -d - 0.046, 0.012), pitch=-13):  # leaning at the eave
        for s in (-1, 1):
            p.tube([(s * 0.013, 0, 0), (s * 0.011, 0, 0.17)], 0.0022, "wood_raw", 4, (0.75, 0.58, 0.36, 0))
        for k in range(7):
            p.tube([(-0.013, 0, 0.016 + 0.022 * k), (0.013, 0, 0.016 + 0.022 * k)], 0.0016, "wood_raw", 3, (0.75, 0.58, 0.36, 0), caps=False)


def shelf_things(p: Mesh, rng: np.random.Generator) -> None:
    with at(p, (-0.385, -0.178, 0)):
        row = ((0.032, 0.15, 0.215, "book03"), (0.024, 0.11, 0.175, "book18"), (0.036, 0.155, 0.235, "book07"), (0.022, 0.11, 0.175, "book22"), (0.03, 0.14, 0.205, "book10"), (0.023, 0.11, 0.175, "book27"), (0.033, 0.145, 0.22, "book12"), (0.022, 0.11, 0.175, "book30"), (0.03, 0.135, 0.2, "book15"))
        spines(p, row, {6: 9, 7: 11, 8: 14}, 4)
    with at(p, (0.04, -0.1, 0)):  # marbles in a jam jar, to the brim
        p.lathe([(0.036, 0), (0.04, 0.012), (0.04, 0.075), (0.033, 0.09), (0.033, 0.1)], "glass_dark", 16, tint=(1, 1, 1, 0))
        for k in range(8):  # those that lie against the glass
            q = -2.9 + 0.85 * (k % 4) + 0.4 * (k // 4)
            ball(p, (0.034 * math.cos(q), 0.034 * math.sin(q), 0.018 + 0.021 * (k // 4) + 0.012 * (k % 2)), 0.011, "plastic", srgb(("#2a62a8", "#a83a34", "#d8c89a", "#2c7a4a", "#c87a24")[k % 5], "plastic"), 8, 4)
        p.lathe([(0.036, 0.1), (0.036, 0.114), (0.0004, 0.115)], "chrome", 16, tint=srgb("#a83a34", "chrome"))
    with at(p, (0.16, -0.1, 0.052), 25, roll=58):  # a humming top at rest on its side
        p.lathe([(0.0005, -0.062), (0.008, -0.05), (0.05, -0.006), (0.054, 0.003), (0.045, 0.014), (0.01, 0.03), (0.006, 0.075), (0.014, 0.079), (0.0004, 0.088)], "paint", 18, tint=srgb("#c8322c"))
        p.lathe([(0.0545, -0.002), (0.0555, 0.002), (0.0535, 0.006)], "paint", 18, tint=srgb("#e8c84a"))
    with at(p, (0.3, -0.1, 0), -14):  # a snow globe, a house in it; it has settled long ago
        p.lathe([(0.042, 0), (0.044, 0.01), (0.036, 0.03)], "oak", 18, tint=(0.4, 0.28, 0.2, 0))
        ball(p, (0, 0, 0.068), 0.043, "ice", (0.5, 0.58, 0.68, 0), 16, 9)
        p.poly([(-0.02, -0.0405, 0.05), (0.02, -0.0405, 0.05), (0.02, -0.0435, 0.07), (0.0, -0.043, 0.085), (-0.02, -0.0435, 0.07)], "paper", ink("#a83a34"))


def closet(a: Asset, rng: np.random.Generator) -> None:
    p = a.near
    p.box((-8.82, 2.83, 1.70), (-7.55, 3.25, 1.72), "trim", WHITE, skip="lrk")
    p.tube([(-8.82, 2.96, 1.60), (-7.55, 2.96, 1.60)], 0.014, "metal", 6, caps=False)
    for k, (x, yaw, w, long, hue, arm) in enumerate(((-8.26, 66, 0.3, 0.66, "#8a2f4a", 0.0), (-8.06, 58, 0.31, 0.46, "#c8a848", 0.34), (-7.85, 70, 0.3, 0.55, "#4a6a9a", 0.0))):
        with at(p, (x, 2.96, 1.60), yaw):
            pair_of(p, w, long, 0.07, "cloth_plain", srgb(hue, "cloth_plain"), wide=0.52 if arm else 0.60, seed=k + 1, nu=18, sleeves=((0.045, -0.02, arm), (0.04, 0.0, arm)) if arm else (), round_=0.038, waist=0 if arm else 0.26)
    with at(p, (-8.02, 3.0, 1.72)):  # games, worn at the corners, and the sleeping bag from camp
        z = 0.0
        for k, (w, d, h, hue, face) in enumerate(((0.44, 0.27, 0.05, "#2a4a7a", "game_castle"), (0.4, 0.27, 0.045, "#a83028", "game_harvest"), (0.36, 0.25, 0.06, "#2c6a48", "puzzle_box"), (0.26, 0.2, 0.04, "#c8a030", ""))):
            with at(p, (0.24, -0.02, z), 4 * math.sin(k * 2.3)):
                p.box((-w / 2 + 0.003, -d / 2 + 0.003, 0), (w / 2 - 0.003, d / 2, h * 0.5), "paper", dim(ink(hue), 0.7), skip="bkt")
                p.bevel_box((-w / 2, -d / 2, h * 0.3), (w / 2, d / 2, h - 0.0008), 0.002, "paper", ink(hue))  # lid over box
                if face:
                    hang_ = -d / 2 - 0.0006
                    with at(p, (0, hang_, h * 0.65)):
                        covered(p, "wares", face, w * 0.96, h * 0.6, lambda u, v, w=w, h=h: np.c_[(u - 0.5) * w * 0.96, 0 * u, (v - 0.5) * h * 0.6], 1, 1)
            z += h
        with at(p, (-0.28, -0.03, 0.115), 4):
            dye = srgb("#3f5e44", "cloth_plain")
            p.tube([(-0.25, 0, 0), (-0.2, 0, 0), (0.2, 0, 0), (0.25, 0, 0)], [0.098, 0.113, 0.113, 0.098], "cloth_plain", 9, dye)
            for s in (-1, 1):
                p.tube([(s * 0.13, 0, 0), (s * 0.155, 0, 0)], 0.1155, "cloth_plain", 9, srgb("#1c1c20", "cloth_plain"), caps=False)
                p.tube([(s * 0.2535 + 0 * q, 0.014 * q ** 0.5 * 2.2 * math.cos(q), 0.014 * q ** 0.5 * 2.2 * math.sin(q)) for q in np.linspace(0.4, 9.2, 9)], 0.005, "cloth_plain", 3, srgb("#a8483a", "cloth_plain"), caps=False)
    white, red = srgb("#d8d2c4", "plastic"), srgb("#a83028", "plastic")
    for x, y, yaw, m in ((-8.13, 2.86, 170, 1), (-7.97, 2.83, 197, -1)):  # roller skates: a boot on a plate, four wheels, a stop at the toe
        with at(p, (x, y, 0), yaw):
            for sy in (-0.07, 0.07):
                p.tube([(-0.05, sy, 0.024), (0.05, sy, 0.024)], 0.005, "metal", 5)
                p.bevel_box((-0.02, sy - 0.018, 0.026), (0.02, sy + 0.018, 0.047), 0.005, "metal", (0.4, 0.4, 0.4, 0))
                for sx in (-1, 1):
                    with at(p, (sx * 0.026, sy, 0.024), pitch=90), at(p, yaw=90), at(p, pitch=90 * sx):
                        p.lathe([(0.02, 0.0), (0.024, 0.005), (0.024, 0.02), (0.019, 0.026), (0.008, 0.024), (0.0004, 0.027)], "plastic", 12, tint=srgb("#c86a24", "plastic"))
            p.bevel_box((-0.032, -0.112, 0.046), (0.032, 0.105, 0.053), 0.003, "metal")
            with at(p, (0, -0.12, 0.03), pitch=28):
                p.lathe([(0.012, 0.022), (0.017, 0.0), (0.015, -0.014), (0.0004, -0.015)][::-1], "rubber", 10, tint=red)
            # The boot in one skin: toe, instep, shaft, its tongue and laces
            st = ((-0.128, 0.018, 0.056, 0.085), (-0.115, 0.032, 0.054, 0.102), (-0.075, 0.039, 0.054, 0.112), (-0.03, 0.037, 0.054, 0.132), (0.0, 0.035, 0.054, 0.168))
            t = np.linspace(-0.15, math.pi + 0.15, 11)
            v = np.vstack([np.c_[w * np.cos(t) + 0.006 * m * (yy < -0.06), np.full(11, yy), lo + (hi - lo) * np.clip(np.sin(t), 0, 1) ** 0.6] for yy, w, lo, hi in st])
            p.add(v, [(j * 11 + i, (j + 1) * 11 + i, (j + 1) * 11 + i + 1, j * 11 + i + 1) for j in range(len(st) - 1) for i in range(10)], "plastic", white, smooth=True)
            p.poly([tuple(q) for q in v[:11]], "plastic", white)
            a_ = np.arange(15) / 14 * 2 * math.pi
            loops = [np.c_[w * np.cos(a_), cy + d * np.sin(a_), np.full(15, z)] for z, w, d, cy in ((0.054, 0.034, 0.052, 0.052), (0.1, 0.037, 0.056, 0.05), (0.15, 0.036, 0.054, 0.046), (0.19, 0.039, 0.052, 0.048), (0.212, 0.043, 0.056, 0.05), (0.218, 0.040, 0.053, 0.05), (0.19, 0.033, 0.046, 0.05))]
            p.add(np.vstack(loops), [(j * 15 + i, j * 15 + i + 1, (j + 1) * 15 + i + 1, (j + 1) * 15 + i) for j in range(len(loops) - 1) for i in range(14)], "plastic", np.repeat(np.array([white, white, white, white, red, red, dim(white, 0.15)]), 15, 0), smooth=True)
            p.poly([tuple(q) for q in loops[-1][:-1]], "cloth_plain", (0.1, 0.09, 0.08, 0))
            for k in range(5):
                z = 0.125 + 0.02 * k
                y_ = -0.014 - 0.012 * (k == 0) - 0.022 * (k < 1)
                p.tube([(-0.018, y_ + 0.012 - 0.004 * k, z), (0, y_ - 0.0005 * k, z + 0.003), (0.018, y_ + 0.012 - 0.004 * k, z + 0.002)], 0.0025, "cloth_plain", 4, red, caps=False)


def floor_things(p: Mesh, rng: np.random.Generator) -> None:
    for x, y, yaw, left in ((-7.45, 1.51, 204, False), (-7.29, 1.45, 172, True)):  # stepped out of
        with at(p, (x, y, 0), yaw):
            slipper(p, srgb("#8a6a9a", "wool"), left, 0.205)
    # Her school bag on its hook by the door, and the badge she cut for it
    with on(p, "W", -7.45, 2.93, 1.30):
        p.box((-0.12, -0.014, -0.03), (0.12, 0, 0.03), "trim", WHITE, skip="k")
        for x in (-0.08, 0.08):
            p.tube([(x, -0.012, -0.005), (x, -0.034, -0.006), (x, -0.045, 0.002), (x, -0.049, 0.018)], [0.005, 0.0045, 0.0045, 0.005], "metal", 7, srgb("#a87c34", "metal"))
            ball(p, (x, -0.0495, 0.023), 0.0085, "metal", srgb("#a87c34", "metal"), 9, 5)
        # Her skipping rope over the other hook, twice doubled, its grips knocking at the wall
        rope, red = srgb("#d8d0b8", "wool"), srgb("#c8322c")
        for k, (x, low) in enumerate(((0.052, -0.5), (0.066, -0.46), (0.093, -0.49), (0.107, -0.53))):
            cable(p, [(0.08 + 0.25 * (x - 0.08), -0.047 + 0.004 * k, 0.006), (x, -0.036, -0.06), (x + 0.004 * (-1) ** k, -0.018, low * 0.6), (x + 0.012 * (k - 1.5), -0.012, low)], 0.0045, rope, 5, 3, "wool")
        for x0, x1, z in ((0.034, 0.066, -0.5), (0.093, 0.125, -0.51)):
            cable(p, [(x0, -0.012, z + 0.01), ((x0 + x1) / 2, -0.011, z - 0.025), (x1, -0.012, z + 0.01)], 0.0045, rope, 5, 3, "wool")
        for x, z, lean in ((0.052, -0.27, 3), (0.112, -0.33, -4)):
            with at(p, (x, -0.034, z), roll=lean):
                p.lathe([(0.006, 0.0), (0.0125, -0.004), (0.0135, -0.03), (0.0105, -0.075), (0.012, -0.1), (0.0004, -0.106)][::-1], "paint", 10, tint=red)
        dye = srgb("#30508a", "cloth_plain")
        with at(p, (-0.08, -0.02, 0)):
            p.tube([(-0.03, -0.03, -0.1), (0, -0.03, 0.006), (0.03, -0.03, -0.1)], 0.007, "cloth_plain", 4, dim(dye, 0.6), caps=False)
            puff(p, (-0.13, -0.13, -0.47), (0.13, -0.005, -0.08), 0.045, "cloth_plain", dye, 0.012, 4, wob=0.01, seed=3)
            puff(p, (-0.1, -0.175, -0.45), (0.1, -0.12, -0.26), 0.025, "cloth_plain", dim(dye, 0.8), 0.006, skip="k")
            with at(p, (0.045, -0.147, -0.18)):
                star(p, 0.034, "paper", ink("#e8c84a"), 0.004)


def glow_stars(p: Mesh, rng: np.random.Generator) -> None:
    """On the ceiling over her pillow, where one can reach from the bed: a dipper, and then whatever was left. One came down."""
    dipper = ((-8.5, 0.62), (-8.3, 0.7), (-8.13, 0.66), (-7.98, 0.75), (-7.92, 0.95), (-7.68, 0.97), (-7.66, 0.74))
    rest = ((-8.55, 1.15), (-8.25, 1.3), (-7.9, 1.42), (-7.45, 1.25), (-7.3, 0.7), (-8.1, 0.4), (-7.6, 0.42), (-8.6, 1.75), (-7.1, 1.05))
    for i, (x, y) in enumerate(dipper + rest):
        with at(p, (x, y, CEIL - 0.004), float(rng.uniform(0, 72)), pitch=90):
            star(p, 0.036 if i < 7 else float(rng.uniform(0.018, 0.034)), "lit", glow("#7dff9a", 0.5 if i < 7 else 0.32))
    with at(p, (-7.62, 1.36, 0.006), 31), flatly(p, 0, 0, 0):
        star(p, 0.03, "lit", glow("#7dff9a", 0.3))


EYES = ((-8.8, 0.2, FLOOR + 1.0, -6.1, 3.3, FLOOR + 1.9), (-7.6, 3.3, FLOOR + 1.2, -5.8, 4.3, FLOOR + 1.9), (-13, -9, 1.2, -3, 0, 2.1))
"""Where one may stand and see into this room: in it, before its door, in the street."""


def girl(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(71)
    closet_leaves(a)
    lies = window_side(a)
    desk_side(a)
    # A low chest at the foot of the bed
    with on(p, "E", -6.10, 0.60):
        p.box((-0.35, -0.41, 0.07), (0.35, -0.014, 0.402), "trim", dim(WHITE, 0.96), skip="btk")
        for x0, x1 in ((-0.36, -0.3), (0.3, 0.36)):  # stiles down to the feet, rails between
            p.bevel_box((x0, -0.42, 0.0), (x1, -0.40, 0.4), 0.003, "trim", WHITE)
        for z0, z1 in ((0.05, 0.115), (0.34, 0.4)):
            p.bevel_box((-0.3, -0.418, z0), (0.3, -0.40, z1), 0.003, "trim", WHITE)
        p.box((-0.33, -0.39, 0.0), (0.33, -0.05, 0.07), "trim", dim(WHITE, 0.25), skip="btk")
        p.bevel_box((-0.378, -0.438, 0.403), (0.378, -0.002, 0.43), 0.007, "trim", dim(WHITE, 1.05))
        a.solid_box(-0.36, -0.42, 0.36, 0, 0.8)
    with on(p, "W", -8.62, 1.76):
        stage(a, rng)
        beside_stage(a, rng)
    with on(p, "E", -6.10, 1.80, 1.44):
        storyboard(p, rng)
    # Shelf over the stage
    with on(p, "W", -8.82, 1.76, 1.02):
        p.bevel_box((-0.4, -0.2, 0), (0.4, 0, 0.022), 0.006, "trim", WHITE)
        for x in (-0.3, 0.3):
            slab_ = [(0.0, 0.0), (-0.165, 0.0), (-0.165, -0.018), (-0.12, -0.03), (-0.06, -0.062), (-0.028, -0.105), (-0.022, -0.15), (0.0, -0.15)]
            v = np.array([(x + e, y, z) for e in (-0.009, 0.009) for y, z in slab_])
            p.add(v, [range(7, -1, -1), range(8, 16), *[(i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(1, 7)]], "trim", WHITE)
    with on(p, "W", -8.815, 0.72, 1.62):
        printed(p, 0.6, 0.44, "planet", (0.03, 0.045, 0.0, 0.008), rng)
        for x, z, yaw in ((-0.28, 0.2, 40), (0.282, 0.205, -48), (-0.282, -0.2, -44)):
            sticky(p, x, z, yaw, y=-0.004 if z > 0 else -0.02)
    with on(p, "E", -6.10, 0.62, 1.58), at(p, (0, -0.004, 0), roll=1.4):
        printed(p, 0.62, 0.48, "horse", (0.012, 0.0, 0.05, 0.0), rng)
        for x, z, yaw in ((-0.29, 0.22, 42), (0.29, -0.22, 40), (-0.29, -0.22, -50)):
            sticky(p, x, z, yaw, y=-0.004 if z > 0 else -0.012)
    desk_things(a, rng)
    on_bed(p, rng, lies)
    with on(p, "E", -6.10, 0.60, 0.43):
        dolls_house(p)
    with on(p, "W", -8.82, 1.76, 1.042):
        shelf_things(p, rng)
    closet(a, rng)
    floor_things(p, rng)
    glow_stars(p, rng)
    woven(p, first)
    seen_only(p, first, *EYES)
    in_sight(p, first, (-8.65, 0.35, FLOOR + 1.0, -6.25, 3.1, FLOOR + 1.8), (-7.0, 3.4, FLOOR + 1.2, -6.3, 4.2, FLOOR + 1.8), (-9.5, -4, 1.3, -5.5, -0.4, 2.1), lamps=[k for k in a.lamps if k["room"] == "girl"])
