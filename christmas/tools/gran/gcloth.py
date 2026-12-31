"""Cloth for the grandmother's night rooms: how a sheet that drape.py let fall is laid into a mesh, cut, thinned and given an edge; pillows; what hangs from a hook with nobody in it; curtains on a rod.
The first half stood in tools/home/girl.py and is kept here, so that both houses may go their own way."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence

import numpy as np
from drape import KEPT, curtain, fall
from kit import PLAIN, Mesh, Tint, srgb
from small import true_folds
from things import at, dim, puff

BRASS = srgb("#a8823c", "chrome")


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


def show(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint = PLAIN, hue: Callable[[int, int], Tint] | None = None, thick: float = 0.005, sewn: int = 0, puffed: float = 0.004, back: bool = True, rim: bool = True, lining: Callable[[int, int], Tint] | None = None, mm: float = 1.2, keep: np.ndarray | None = None) -> list[tuple[int, int]]:
    """A fallen sheet in the mesh. back, rim: whether its other side and the edge between the two are made; lining: the colours of the other side, if they are not the same. hue(i, j): a colour for each cell. sewn: stitched through along every so many cells, the wadding standing up between. mm: how far off a true fold it may be.
    keep: something for each cell (rows, columns); where it changes the line stays. Gives for each face of its front the cell (i, j) of x it was cut from."""
    if sewn:
        j, i = np.indices(x.shape[:2])
        x = x + outward(x) * np.where((i % sewn == 0) | (j % sewn == 0), -puffed, puffed)[..., None]
    was = x, rest
    tables = [np.array([[c(i, j) for i in range(x.shape[1] - 1)] for j in range(x.shape[0] - 1)], float) for c in (hue, lining) if c] + ([keep] if keep is not None else [])
    x, rest, ci, cj = true_folds(x, rest, *tables, mm=mm) if mm else (x, rest, np.arange(x.shape[1]), np.arange(x.shape[0]))
    (nv, nu), way, uv = x.shape[:2], outward(x) * thick / 2, rest.reshape(-1, 2)
    each = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    top, low = (x + way).reshape(-1, 3), (x - way).reshape(-1, 3)
    first = len(p.faces)
    p.add(top, each, mat, tint, uv, True)
    if back:  # seen through glass or for a moment where the front turns away: fewer points, on a grid of its own
        far, uv_, bi, bj = true_folds(*was, *tables, mm=(3.0, 5.0)) if mm else (x, rest, ci[: nu - 1], cj[: nv - 1])
        m, k_ = far.shape[1], far.shape[0]
        under = [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(k_ - 1) for i in range(m - 1)]
        start = len(p.faces)
        p.add((far - outward(far) * thick / 2).reshape(-1, 3), under, mat, tint, uv_.reshape(-1, 2), True)
        for k in range(len(under)) if hue else ():
            p.tints[start + k] = np.tile(np.asarray((lining or hue)(int(bi[k % (m - 1)]), int(bj[k // (m - 1)])), float), (4, 1))
    if rim:
        rim_ = [*range(nu), *(j * nu + nu - 1 for j in range(1, nv)), *((nv - 1) * nu + i for i in range(nu - 2, -1, -1)), *(j * nu for j in range(nv - 2, 0, -1))]
        m = len(rim_)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top[rim_], axis=0), axis=1))]
        p.add(np.vstack([top[rim_], low[rim_]]), [(k, m + k, m + (k + 1) % m, (k + 1) % m) for k in range(m)], mat, hue(0, 0) if hue else tint, np.c_[np.r_[run, run], np.repeat((0, thick), m)], True)
    for k in range(len(each) if hue else 0):
        j, i = divmod(k, nu - 1)
        p.tints[first + k] = np.tile(np.asarray(hue(int(ci[i]), int(cj[j])), float), (4, 1))
    return [(int(i), int(j)) for j in cj for i in ci]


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


def plump(p: Mesh, w: float, d: float, tint: Tint, fill: float = 0.085, nu: int = 16, nv: int = 11, dent: tuple[float, float, float, float] | None = None, seed: int = 0, mat: str = "cloth_plain", hem: Tint | None = None, seconds: float = 1.5, ticking: Tint | None = None) -> np.ndarray:
    """A pillow: two sheets of w by d sewn together at their rims and blown up to `fill` metres of feathers on the average, less than they could hold, so that they crease. It lies on z 0, middle at the origin.
    dent: x, y and height of the middle of a head and how round it is (metres). hem: colour of the case's open end, at +x; ticking: of every other stripe along it. Gives its upper side, for `height`."""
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
    i, j = np.meshgrid(np.arange(nu), np.arange(nv))
    outer = (i == 0) | (i == nu - 1) | (j == 0) | (j == nv - 1)  # of its underside only what its rim does not hide
    hemmed = (i == nu - 2) & bool(hem)
    up_, more, ci, cj = true_folds(x[grid], np.concatenate([rest, x[under]], -1), outer, hemmed, *([j % 2] if ticking else []), mm=1.2)
    k = up_.shape[1]
    cells_ = [(b * k + a, b * k + a + 1, (b + 1) * k + a + 1, (b + 1) * k + a) for b in range(len(cj)) for a in range(len(ci))]
    flat = more[..., :2].reshape(-1, 2)
    first = len(p.faces)
    p.add(up_.reshape(-1, 3), cells_, mat, tint, flat, smooth=True)
    for c in range(len(cells_)) if hem else ():
        if ci[c % len(ci)] == nu - 2:
            p.tints[first + c] = np.tile(np.asarray(hem, float), (4, 1))
    for c in range(len(cells_)) if ticking else ():
        if cj[c // len(ci)] % 2:
            p.tints[first + c] = np.tile(np.asarray(ticking, float), (4, 1))
    p.add(more[..., 2:].reshape(-1, 3), [f[::-1] for c, f in enumerate(cells_) if outer[cj[c // len(ci)], ci[c % len(ci)]]], mat, tint, flat, smooth=True)
    return x[:n].reshape(nv + 1, nu + 1, 3)


def knob(p: Mesh, x: float, y: float, z: float, r: float = 0.016, tint: Tint | None = None, mat: str = "chrome", sides: int = 7) -> None:
    """Turned, on a front that faces -y."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(r * 0.55, 0), (r * 0.42, 0.01), (r, 0.02), (r * 0.8, 0.0275), (0.0004, 0.03)], mat, sides, tint=tint or srgb("#b08a40", "chrome"))


def mattress(wide: float, long: float, z0: float, z1: float, tint: Tint = (0.94, 0.9, 0.83, 0)) -> Mesh:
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


def spot(x: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """A sheet's points (or which way it faces) between its corners: column i, row j, both broken numbers."""
    i, j = np.clip(i, 0, x.shape[1] - 1), np.clip(j, 0, x.shape[0] - 1)
    a, b = np.minimum(i.astype(int), x.shape[1] - 2), np.minimum(j.astype(int), x.shape[0] - 2)
    fi, fj = (i - a)[..., None], (j - b)[..., None]
    return (x[b, a] * (1 - fi) + x[b, a + 1] * fi) * (1 - fj) + (x[b + 1, a] * (1 - fi) + x[b + 1, a + 1] * fi) * fj


def layer(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint, lift: float = 0.0, seen: Callable[[int, int], bool] = lambda i, j: True, edge: float = 0.006, rims: str = "lrtb", mm: float = 1.4, keep: np.ndarray | None = None) -> list[tuple[int, int]]:
    """One of several cloths that lie on each other: the cells of a sheet that are seen, `lift` over it, and an edge turned down all round (rims: l r its first and last column, b t its first and last row).
    keep and what it gives: as `show`."""
    shown = np.array([[bool(seen(i, j)) for i in range(x.shape[1] - 1)] for j in range(x.shape[0] - 1)])
    x, rest, ci, cj = true_folds(x, rest, shown, *([keep] if keep is not None else []), mm=mm)
    (nv, nu), q = x.shape[:2], x + outward(x) * lift
    flat = q.reshape(-1, 3)
    f = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1) if shown[cj[j], ci[i]]]
    p.add(flat, f, mat, tint, rest.reshape(-1, 2), True)
    low = (q - outward(x) * edge).reshape(-1, 3)
    side = {"b": [*range(nu)], "r": [j * nu + nu - 1 for j in range(nv)], "t": [(nv - 1) * nu + i for i in range(nu)][::-1], "l": [j * nu for j in range(nv)][::-1]}
    for k, e in side.items():
        if k in rims:
            m = len(e)
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat[e], axis=0), axis=1))]
            p.add(np.vstack([flat[e], low[e]]), [(c, m + c, m + c + 1, c + 1) for c in range(m - 1)], mat, dim(tint, 0.86), np.c_[np.r_[run, run], np.repeat((0, edge), m)], True)
    return [(int(i), int(j)) for j in cj for i in ci if shown[j, i]]


# --- What hangs from a hook
def limp(p: Mesh, way: Sequence[Sequence[float]], r: Sequence[float], mat: str, tint: Tint, seed: int = 0, sides: int = 12, fine: int = 3, thin: float = 0.4, lining: Tint | None = None) -> None:
    """An empty sleeve, its shoulder first: flat where nothing fills it, pulled into slanting creases, more of them at the elbow; one looks into it at its end."""
    q = np.asarray(way, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    c = np.stack([np.interp(s, range(len(q)), q[:, k]) for k in range(3)], -1)
    for _ in range(2):
        c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
    r_ = np.interp(s, range(len(q)), r)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = np.cross(d, (0.0, 1.0, 0.03))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    toward = np.cross(d, out)
    a = np.arange(sides + 1) / sides * 2 * math.pi
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    bend = np.exp(-(((run / run[-1] - 0.52) / 0.2) ** 2))[:, None]
    slant = run[:, None] * 62 + 2.4 * np.cos(a + seed) + seed
    crease = 1 + (0.03 + 0.075 * bend) * np.sin(slant) + 0.05 * np.sin(2 * a + seed + run[:, None] * 9)
    v = c[:, None] + (r_[:, None] * crease)[..., None] * (np.cos(a)[None, :, None] * out[:, None] + thin * np.sin(a)[None, :, None] * toward[:, None])
    m = sides + 1
    uv = np.stack(np.meshgrid(a * float(np.max(r)), run), -1).reshape(-1, 2)
    p.add(v.reshape(-1, 3), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(c) - 1) for i in range(sides)], mat, tint, uv, smooth=True)
    dark = lining or dim(tint, 0.35)  # the hem goes round, and in
    e = v[-1, :-1]
    mid = e.mean(0)
    ring = np.vstack([e, mid + (e - mid) * 0.9, mid + (e - mid) * 0.8 - d[-1] * 0.05])
    n = sides
    p.add(ring, [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in (0, 1) for i in range(n)], mat, np.vstack([np.tile(dim(tint, 0.9), (n, 1)), np.tile(dark, (2 * n, 1))]), smooth=True)
    p.poly(ring[2 * n :], mat, dim(dark, 0.5))


def corner_mean(p: Mesh, face: int) -> np.ndarray:
    """The middle of one of the last faces, as it lies in the asset."""
    f, n = p.faces[face], p.count
    for v in reversed(p.verts):
        n -= len(v)
        if f[0] >= n:
            return v[[i - n for i in f]].mean(0)
    raise IndexError(face)


def k_(z: float, deep: float) -> float:
    """How open a neck is at a height: 1 at its top, 0 where the fronts meet."""
    return float(np.clip((z + deep) / (deep - 0.05), 0, 1))


def hung_up(p: Mesh, long: float, half: float, flare: float, mat: str, tint: Tint, *, seed: int = 0, lap: float = 0.03, deep: float = 0.055, stiff: float = 0.4, belt: tuple[float, float] | None = None, sewn: int = 0, nu: int = 28, nv: int = 20,
            arm: float = 0.58, r: float = 0.056, lapel: tuple[float, float] = (0.36, 0.062), facing: Tint | None = None, lining: Tint | None = None, buttons: Sequence[float] = (), bone: Tint = (0.06, 0.05, 0.045, 0)) -> Callable[[float, float, float], np.ndarray]:
    """A coat or a robe that hangs by the loop in its neck from a hook at the origin, the wall at y 0. half: from the neck to where the sleeve is set in; flare: half its width at the hem; long: all of it. lap: how far to the right (+x) of the
    middle its upper front ends. belt: how far down, and to what share of its width it draws in. lapel: how far down the fronts are turned back, and how wide. Gives front(s, z, off): the place on it at x s and height z, off it by so much."""
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1))
    top_x = half * np.sign(u) * np.abs(u) ** 0.86
    round_ = np.sqrt(np.clip(1 - np.abs(u) ** 2.2, 0, 1))
    slope = -0.012 - 0.115 * np.abs(u) ** 1.35 - 0.05 * np.exp(-((u / 0.2) ** 2))
    down = 1 - v
    rng = np.random.default_rng(seed)
    n = 3.4
    wave = np.sin(u * n * math.pi + rng.uniform(0, 6)) + 0.5 * np.sin(u * n * 1.9 * math.pi + rng.uniform(0, 6))
    wide = top_x * (1 + (flare / half - 1) * np.clip(down * 1.25, 0, 1))
    q = np.stack([wide, -(0.012 + deep * round_ * (1 - 0.35 * down)) - 0.016 * wave * np.clip(down * 2.2, 0, 1) * round_, slope - (long + slope) * down], -1)
    pins = v > 1 - 1e-6
    if belt:
        row = int(np.argmin(np.abs(down[:, 0] * long - belt[0])))
        q[row, :, 0] *= belt[1]
        pins = pins | (np.arange(nv + 1)[:, None] == row)
    rest = np.stack([top_x * (1 + (flare / half * 1.1 - 1) * np.clip(down * 1.3, 0, 1)) * 1.03, -down * (long + slope)], -1)
    x = fall(q, rest, pins, wall=-0.003, seconds=1.4, stiff=stiff, rounds=10, thick=0.004, seed=seed)
    if sewn:  # quilted: stitched along every so many cells, the wadding standing up between
        j, i = np.indices(x.shape[:2])
        x = x + outward(x) * np.where((i % sewn == 0) | (j % sewn == 0), -0.003, 0.0035)[..., None]
    # Two fronts, one over the other
    first = len(p.faces)
    k = int(np.argmin(np.abs(x[nv // 2, :, 0] - lap)))
    under = x[:, k - 3 :], rest[:, k - 3 :]
    over = x[:, : k + 1], rest[:, : k + 1]
    layer(p, *under, mat, tint, 0.0, edge=0.004, rims="br")
    layer(p, *over, mat, tint, 0.007, edge=0.011, rims="brl")
    out = outward(x)
    m = p.frames[-1]
    home = np.linalg.inv(m)
    for i in range(first, len(p.faces)):  # between the turned-back fronts one looks at the lining of the back
        c = home[:3, :3] @ corner_mean(p, i) + home[:3, 3]
        if c[2] > -lapel[0] and lap + (-0.06 - lap) * k_(c[2], lapel[0]) < c[0] < lap + (0.06 - lap) * k_(c[2], lapel[0]):
            p.tints[i] = np.tile(np.asarray(lining or dim(tint, 0.45), float), (len(p.tints[i]), 1))

    def front(s: float, z: float, off: float = 0.008) -> np.ndarray:
        j = int(np.argmin(np.abs(x[:, nu // 2, 2] - z)))
        row = x[j]
        i = float(np.interp(s, row[:, 0], np.arange(nu + 1)))
        j_ = float(np.interp(z, [x[max(j - 1, 0), int(i), 2], x[min(j + 1, nv), int(i), 2]], [max(j - 1, 0), min(j + 1, nv)]))
        a, b = np.array([i]), np.array([j_])
        return (spot(x, a, b) + spot(out, a, b) * off)[0]
    # The neck: the lining of the back in shadow, the loop on its hook, a collar that stands behind and lies down in front, and runs into the turned-back fronts
    dye, inner = facing or dim(tint, 1.12), lining or dim(tint, 0.45)
    p.poly([(-0.07, -0.006, -0.09), (0.07, -0.006, -0.09), (0.062, -0.006, -0.03), (0.046, -0.006, 0.0), (0.02, -0.006, 0.012), (-0.02, -0.006, 0.012), (-0.046, -0.006, 0.0), (-0.062, -0.006, -0.03)], mat, inner)
    fall_, broad = lapel
    m = 13
    t = np.linspace(0, 1, m)
    zs = np.interp(t, [0, 0.14, 0.3, 1], [0.012, 0.004, -0.045, -fall_])
    spread = broad * np.interp(t, [0, 0.14, 0.3, 0.36, 0.43, 0.5, 1], [0.7, 0.8, 1.05, 1.1, 0.72, 1.12, 0.03])  # the notch where collar and front meet
    for g in (-1, 1):
        turn = np.interp(t, [0, 0.14, 0.3, 1], [0, g * 0.044, g * 0.06, lap + 0.004 * g])  # the line along which it turns over
        rows = []
        for a, off in ((-0.1, 0.002), (0.0, 0.016), (0.45, 0.0185), (1.0, 0.012), (1.0, 0.002)):
            w = turn + g * spread * a
            z = zs - np.interp(t, [0, 0.3, 0.5], [0.05, 0.03, 0.0]) * max(a, 0)
            free = np.clip((t - 0.1) / 0.2, 0, 1)  # behind the neck it stands free of the cloth
            rows += [np.array([w[i], -0.014 - off - 0.35 * abs(turn[i]), z[i]]) * (1 - free[i]) + front(float(np.clip(w[i], -half, half)), z[i], off) * free[i] for i in range(m)]
        p.add(np.array(rows), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i)[::g] for j in range(4) for i in range(m - 1)], mat, dye, smooth=True)
    p.tube([(-0.012, -0.012, 0.006), (-0.005, -0.03, 0.016), (0.005, -0.03, 0.016), (0.012, -0.012, 0.006)], 0.0024, "metal", 5, BRASS, caps=False)
    for z in buttons:
        c = front(lap - 0.028, -z, 0.009)
        with at(p, c, pitch=90):
            p.lathe([(0.0125, 0), (0.0135, 0.003), (0.011, 0.0055), (0.0075, 0.0045), (0.0004, 0.0045)], "plastic", 12, tint=bone)
    for g in (-1, 1):
        a = half - 0.02
        way = [(g * (a - 0.035), -0.026, -0.092), (g * (a + 0.006), -0.034, -0.135), (g * (a + 0.026), -0.040, -0.24), (g * (a + 0.026), -0.050, -0.25 - (arm - 0.17) * 0.45), (g * (a + 0.006), -0.072, -0.1 - arm)]
        limp(p, way, [r * 0.6, r * 0.95, r, r * 0.95, r * 0.86], mat, dim(tint, 0.98), seed + 3 + g, lining=inner)
    return front


# --- Curtains
def panel(p: Mesh, x0: float, x1: float, z0: float, z1: float, tint: Tint, *, y: float = -0.075, full: float = 2.0, folds: int = 6, deep: float = 0.026, tied: float | None = None, tie_to: float = 0.0, seed: int = 0, lean: float = 0.0, rings: float = 0.0, cells: tuple[int, int] = (22, 11), mat: str = "curtain",
          cell: float = 0.034, band: Tint | None = None, sill: float | None = None, mm: float | tuple[float, float] = (1.3, 3.0)) -> np.ndarray:
    """One side of a pair, hung clear of the wall: y is the plane of its folds, z1 its upper edge, x1 > x0. rings: the radius of a rod it hangs from by a ring to every other fold, its axis at y and as far over the edge as a ring needs. A hem is
    turned up below, two fingers wide; band: its colour. sill: how high the stool of its window lies, which keeps the folds off the wall. mm: how far off a true fold it may be; `cells`, how many there once were, says nothing any more."""
    x = curtain(Mesh(), x0, x1, z0, z1, mat, PLAIN, full=full, folds=folds, deep=deep, seed=seed, lean=lean, cell=cell, tied=tied, tie_to=tie_to)
    nv, nu = x.shape[0] - 1, x.shape[1] - 1
    rest = np.stack(np.meshgrid(np.linspace(0, abs(x1 - x0) * full, nu + 1), np.linspace(0, z1 - z0, nv + 1)), -1)
    first = x[0] + (x[1] - x[0]) * min(0.7, 0.055 * nv / (z1 - z0))  # the hem's seam
    x, rest = np.insert(x, 1, first, 0), np.insert(rest, 1, rest[0] + (0, min(0.7 * rest[1, 0, 1], 0.055)), 0)
    x = x + (0, y, 0)
    if sill is not None:  # 55 mm deep, in both houses: down from there nothing hangs nearer to the wall, above it the cloth comes back little by little
        near = -0.063 + 0.09 * np.maximum(x[..., 2] - sill - 0.01, 0)
        x[..., 1] = (x[..., 1] + near - np.hypot(x[..., 1] - near, 0.006)) / 2
    cut = show(p, x, rest, mat, hue=lambda i, j: (band or dim(tint, 0.9)) if j == 0 else tint, thick=0.003, mm=mm)
    hem = np.broadcast_to(np.arange(nv + 1)[:, None] == 0, (nv + 1, nu))
    x, rest, _, cj = true_folds(x, rest, hem, mm=mm)  # as it did
    a, k = x.shape[1], int(np.argmax(cj > 0))
    assert len(cut) == (a - 1) * len(cj)
    seam = x[k] + outward(x)[k] * 0.0022
    p.add(np.vstack([seam - (0, 0, 0.0016), seam + (0, 0, 0.0016)]), [(i, i + 1, a + i + 1, a + i) for i in range(a - 1)], mat, dim(tint, 0.55), smooth=True)
    if rings:
        hot = [i for i in range(1, a - 1) if x[-1, i, 1] <= min(x[-1, i - 1, 1], x[-1, i + 1, 1])] or [0, a - 1]
        at_x = sorted({round(float(x[-1, i, 0]), 3) for i in (0, *hot, a - 1)})
        at_x = [q for k, q in enumerate(at_x) if k == 0 or q - at_x[k - 1] > 0.045]
        big = rings + 0.0055
        for q in at_x:
            t = np.linspace(0, 2 * math.pi, 8)
            p.tube(np.c_[np.full(8, q) + 0.003 * np.sin(t), y + big * np.sin(t), z1 + 0.012 + big - big * np.cos(t)], 0.0017, "chrome", 3, BRASS, caps=False)
            p.tube([(q, y - 0.001, z1 - 0.012), (q, y, z1 + 0.012)], 0.0013, "chrome", 3, BRASS, caps=False)
    return x


def pole(p: Mesh, x0: float, x1: float, z: float, y: float = -0.075, r: float = 0.008, knob_: bool = True, wall: float = 0.0) -> None:
    """A brass rod on two brackets that come out of the wall, a turned knob at each end."""
    p.tube([(x0, y, z), (x1, y, z)], r, "chrome", 10, BRASS, caps=not knob_)
    for g, x in ((-1, x0), (1, x1)):
        if knob_:
            with at(p, (x, y, z), roll=90 * g):
                p.lathe([(r, -0.002), (r * 1.5, 0.002), (r * 1.5, 0.006), (r * 0.8, 0.01), (r * 1.9, 0.02), (r * 2.0, 0.027), (r * 1.4, 0.036), (0.0004, 0.041)], "chrome", 10, tint=BRASS)
        q = x - g * 0.03
        p.tube([(q, wall, z - 0.02), (q, wall + (y - wall) * 0.6, z - 0.022), (q, y, z - r - 0.001)], [0.0055, 0.0045, 0.0055], "chrome", 6, BRASS, caps=False)
        with at(p, (q, wall, z - 0.02), pitch=90):
            p.lathe([(0.017, 0), (0.0155, 0.004), (0.005, 0.0055)], "chrome", 10, tint=BRASS)
