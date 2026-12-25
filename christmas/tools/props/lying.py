"""How things lie: the side something comes to rest on when it falls over, paper that has been crushed or torn, one shape set down many times."""

from __future__ import annotations

import bmesh
import clash
import kit
from kit import Mesh
from mathutils.bvhtree import BVHTree
from shape import Array, Fine, Vec, clay, nearest, np, soft


def stamp(m: Mesh, t: Fine, warp: object = None) -> None:
    """Sets what was built in a mesh of its own down in the frame that is current: once made, a boot can stand in ten places. A mirroring frame is fine. warp(points) moves its corners first; it then gets its normals anew."""
    v = np.vstack(t.verts)
    fr = m.frames[-1]
    turn = fr[:3, :3]
    flip = np.linalg.det(turn) < 0
    if warp is not None:
        v = warp(v)
    v = v @ turn.T + fr[:3, 3]
    faces = [f[::-1] for f in t.faces] if flip else list(t.faces)
    way = lambda a: a[::-1] if flip else a
    m.faces += [tuple(i + m.count for i in f) for f in faces]
    m.uvs += [way(q) for q in t.uvs]
    m.tints += [way(q) for q in t.tints]
    m.mats += t.mats
    m.smooth += t.smooth
    if isinstance(m, Fine):
        n = np.vstack(t.normals) @ np.linalg.inv(turn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        if warp is not None:
            n[:] = 0
        cuts = np.cumsum([len(f) for f in t.faces])[:-1]
        m.normals += [way(q) for q in np.split(n, cuts)]
    m.verts.append(v)
    m.count += len(v)
    if kit.WATCH:
        clash.remember(m, v, faces)


def rest(v: Array, down: Vec, mass: Vec | None = None) -> Array:
    """The turn (3, 3) that lays a cloud of corners on the side of its hull it would stay on, of those the one looking most nearly `down`. mass: its centre, if that is not the corners' middle."""
    bm = bmesh.new()
    for p in np.unique(np.round(v, 4), axis=0):
        bm.verts.new(p.tolist())
    got = bmesh.ops.convex_hull(bm, input=bm.verts)
    c = np.asarray(mass if mass is not None else v.mean(0), float)
    d = np.asarray(down, float) / np.linalg.norm(down)
    best, way = -9.0, d
    for f in got["geom"]:
        if not isinstance(f, bmesh.types.BMFace):
            continue
        p = np.array([q.co[:] for q in f.verts])
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-10:
            continue
        n /= np.linalg.norm(n)
        if n @ (p[0] - c) < 0:
            n, p = -n, p[::-1]
        # Its weight must hang over this very face, or it would roll on.
        q = c + n * ((p[0] - c) @ n)
        inside = all(np.cross(p[(i + 1) % len(p)] - p[i], q - p[i]) @ n > -1e-7 for i in range(len(p)))
        if inside and n @ d > best:
            best, way = float(n @ d), n
    bm.free()
    z = np.array((0.0, 0, -1))
    axis = np.cross(way, z)
    s, k = np.linalg.norm(axis), float(way @ z)
    if s < 1e-9:
        return np.eye(3) if k > 0 else np.diag((1.0, -1, -1))
    x, y, w = axis / s
    a = np.array([[0, -w, y], [w, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * a + (1 - k) * a @ a


def laid(t: Fine, down: Vec, sink: float = 0.0, warp: object = None, mass: Vec | None = None) -> Fine:
    """The same thing fallen over: turned onto that side, its lowest corner on z = -sink, its middle over the origin."""
    v = np.vstack(t.verts)
    if warp is not None:
        v = warp(v)
    r = rest(v, down, mass)
    w = v @ r.T
    out = Fine()
    out.frames[-1][:3, :3] = r
    out.frames[-1][:3, 3] = (-(w[:, 0].min() + w[:, 0].max()) / 2, -(w[:, 1].min() + w[:, 1].max()) / 2, -w[:, 2].min() - sink)
    stamp(out, t, warp)
    out.frames.pop()
    out.frames.append(np.eye(4))
    return out


# --- Paper
def torn(rng: np.random.Generator, wide: float, high: float, rough: float = 0.02, n: int = 5) -> Array:
    """The outline of a piece torn off a roll: two edges straight, two ragged."""
    s = np.linspace(0, 1, n + 1)
    jag = lambda: rng.normal(0, rough, n + 1) * np.r_[0.4, np.ones(n - 1), 0.4]
    a = np.stack([-wide / 2 + wide * s, -high / 2 + 0 * s], -1)
    b = np.stack([wide / 2 + jag(), -high / 2 + high * s], -1)[1:]
    c = np.stack([wide / 2 - wide * s, high / 2 + jag()], -1)[1:]
    d = np.stack([-wide / 2 + jag(), high / 2 - high * s], -1)[1:-1]
    return np.vstack([a, b, c, d])


def split(poly: Array, p: Array, d: Array) -> tuple[Array | None, Array | None]:
    """A polygon (corners with whatever they carry in further columns) cut along the line through p with direction d, on its first two columns: what lies left of it and right of it."""
    s = d[0] * (poly[:, 1] - p[1]) - d[1] * (poly[:, 0] - p[0])
    sides: list[list] = [[], []]
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if s[i] >= 0:
            sides[0].append(poly[i])
        if s[i] <= 0:
            sides[1].append(poly[i])
        if s[i] * s[j] < 0:
            c = poly[i] + (poly[j] - poly[i]) * s[i] / (s[i] - s[j])
            sides[0].append(c)
            sides[1].append(c)
    return tuple(np.array(q) if len(q) > 2 and (s if k == 0 else -s).max() > 1e-6 else None for k, q in enumerate(sides))


def crushed(outline: Array, folds: int, rng: np.random.Generator, sharp: tuple[float, float] = (15, 75), cuts: list[tuple[Array, Array]] | None = None, wild: float = 0.25) -> list[tuple[Array, Array]]:
    """A sheet creased along so many lines, as a fist does it: pieces of (flat places, places in space), each of them flat, that meet along every crease. sharp: how far a crease is bent, degrees. cuts: lines along which to divide it
    first, for stripes. wild: how far the ridges lean over, 0 for a sheet that was only folded and opened again."""
    parts = [outline]
    for p, d in cuts or []:
        parts = [q for w in parts for q in split(w, p, d) if q is not None]
    lines = []
    size = np.ptp(outline, axis=0).max()
    for k in range(folds):
        t = k * 2.4 + rng.uniform(-0.5, 0.5)
        d = np.array((np.cos(t), np.sin(t)))
        up = np.array((*rng.normal(0, wild, 2), rng.choice((-1.0, 1.0))))
        lines.append((rng.normal(0, size * 0.22, 2), d, np.radians(rng.uniform(*sharp)) / 2, up / np.linalg.norm(up)))
        parts = [q for w in parts for q in split(w, lines[-1][0], d) if q is not None]
    out = []
    for w in parts:
        v = np.c_[w, np.zeros(len(w))]
        # Away from each crease the sheet rises by the sine of its bend and draws in by what the cosine takes: linear within a piece, and the same on both sides of every line.
        for p, (x, y), a, up in lines:
            s = x * (w[:, 1] - p[1]) - y * (w[:, 0] - p[0])
            v = v + np.abs(s)[:, None] * np.sin(a) * up - (s * (1 - np.cos(a)))[:, None] * np.array((-y, x, 0.0))
        out.append((w, v))
    return out


def scrap(m: Mesh, parts: list[tuple[Array, Array]], mat: str, front: object, back: tuple[float, ...], down: Vec | None = (0, 0, -1), sink: float = 0.004, thick: float = 0.0008) -> None:
    """Lays a crushed sheet down on the frame's floor, on the side it comes to rest on. front: a tint, or fn(flat middle) giving one."""
    v = np.vstack([p for _, p in parts])
    if down is not None:
        r = rest(v, down)
        v = v @ r.T
        v -= ((v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min() + sink)
    at = 0
    faces_f, faces_b, tints, flat = [], [], [], []
    for w, _ in parts:
        k = len(w)
        faces_f.append(tuple(range(at, at + k)))
        faces_b.append(tuple(range(at + k - 1, at - 1, -1)))
        tints += [front(w.mean(0)) if callable(front) else front] * k
        flat.append(w)
        at += k
    uv = np.vstack(flat)
    m.add(v, faces_f, mat, np.array(tints, float), uv)
    m.add(v, faces_b, mat, back, uv)


# --- Snow
def settle(m: Mesh, v: Array, faces: list, thick: float, cell: float = 0.03, steep: float = 0.72, low: float = 0.03, rim: float = 0.05, seed: int = 0, keep: object = None, wide: float = 0.05, wander: float = 0.06) -> None:
    """The last hour's snow on whatever has been built (corners and faces, the frame's own axes): on what looks up more than `steep`, thickest away from its edges, its outline cut clean through the cells instead of along them.
    low: nothing below this height. keep(x, y, z): how much stays there, 0 to 1. wide: patches narrower than this hold none. wander: how unevenly it lies."""
    tree = BVHTree.FromPolygons(np.asarray(v, float).tolist(), [tuple(int(i) for i in f) for f in faces], epsilon=0.0)
    lo, hi = v.min(0) - 2 * cell, v.max(0) + 2 * cell
    x, y = np.arange(lo[0], hi[0] + cell, cell), np.arange(lo[1], hi[1] + cell, cell)
    z, up = np.full((len(x), len(y)), np.nan), np.full((len(x), len(y)), -0.2)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            at, n, _, _ = tree.ray_cast((float(a), float(b), float(hi[2]) + 1), (0, 0, -1))
            if at is not None:
                z[i, j], up[i, j] = at[2], abs(n[2])
    gx, gy = np.meshgrid(x, y, indexing="ij")
    hit = ~np.isnan(z)
    if not hit.any():
        return
    _, r, c = nearest(hit)
    z = z[r, c]
    s = soft(up, 3) - steep + wander * clay.noise((len(x), len(y), 1), 0.16, cell, np.random.default_rng(seed))[..., 0]
    s = np.where(hit & (z > low), s, np.minimum(s, -0.05))
    if keep is not None:
        s = np.minimum(s, np.clip(keep(gx, gy, z), 0, 1) - 0.5)
    # A step in height is an edge, whatever its two sides look like.
    jump = np.zeros_like(z)
    jump[1:-1, 1:-1] = np.max([np.abs(z[1:-1, 1:-1] - q) for q in (z[2:, 1:-1], z[:-2, 1:-1], z[1:-1, 2:], z[1:-1, :-2])], 0)
    s = np.where(jump > 2.2 * cell, np.minimum(s, -0.05), s)
    on = s > 0
    away = nearest(~on)[0] * cell
    core = away * 2 > wide
    if not core.any():
        return
    on &= nearest(core)[0] * cell < wide
    s = np.where(on, s, np.minimum(s, -0.04))
    away = nearest(~on)[0] * cell
    t = np.clip((away - 0.5 * cell) / rim, 0, 1)
    lump = 1 + 0.16 * clay.noise((len(x), len(y), 1), 0.14, cell, np.random.default_rng(seed + 1))[..., 0]
    top = z + np.where(on, thick * lump * np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1)) + 0.0015, -0.003)
    if not on.any():
        return
    # Off the thing itself its height is that of the nearest spot with snow, or the rim would dive.
    _, r, c = nearest(on)
    top = np.where(on, top, z[r, c] - 0.004)
    pts, index, out = [], {}, []

    def corner(key: tuple, p: Array) -> int:
        if key not in index:
            index[key] = len(pts)
            pts.append(p)
        return index[key]
    grid = np.stack([gx, gy, top], -1)
    for i, j in np.argwhere(on[:-1, :-1] | on[1:, :-1] | on[:-1, 1:] | on[1:, 1:]):
        ring = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        f = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            if s[a] > 0:
                f.append(corner((a, a), grid[a]))
            if (s[a] > 0) != (s[b] > 0):
                k = float(np.clip(s[a] / (s[a] - s[b]), 0.08, 0.92))
                p = grid[a] + (grid[b] - grid[a]) * k
                p[2] = min(p[2], (z[a] if s[a] > 0 else z[b])) - 0.002
                f.append(corner((min(a, b), max(a, b)), p))
        if len(f) > 2:
            out.append(f)
    p = np.array(pts)
    m.add(p, out, "snow", uv=p[:, :2] + 0.3 * p[:, 2:], smooth=True)


def combed(m: Mesh, first: int) -> None:
    """Snow has no grain: lays the texture of all faces since `first` on from above. A sheet turned round its middle would have it drawn in a whirl."""
    v = np.vstack(m.verts)
    for i in range(first, len(m.faces)):
        p = v[list(m.faces[i])]
        m.uvs[i] = p[:, :2] + 0.35 * p[:, 2:]


__all__ = ["combed", "crushed", "laid", "rest", "scrap", "settle", "split", "stamp", "torn"]
