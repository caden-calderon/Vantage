"""What the props share: sculpting that remembers its parts for painting, thinning a sculpture out, cutting its faces along painted lines, light from a bulb inside, and snow
that settles on whatever was sculpted.

Sculpting is in page axes (x right, y up, z toward the viewer), everything handed to the kit in Blender's (x, -z, y).
A sculpture is a distance field on a grid (`Field`). Its faces are thinned to a budget, made finer along every painted line, cut on it, then laid back onto the field and given the
field's own normals, so few faces still look round and paint has clean edges.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import itertools

import clay
from fewer import fewer
from kit import Asset, Mesh, srgb

Array = np.ndarray
Vec = Sequence[float]
Fn = Callable[[Array], Array]
"""Points (n, 3) to distances (n), negative inside."""
LIGHT = 26.0
"""Watts Blender gives one table lamp (night.py)."""
WARM = (1.0, 0.45, 0.13)
"""A C7 behind milky plastic."""


def blender(p: Array) -> Array:
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


# --- Shapes as functions, to paint with
def ball(at: Vec, r: float | Vec) -> Fn:
    r = np.broadcast_to(np.asarray(r, float), 3)
    return lambda p: clay.ellipsoid(*(p - np.asarray(at, float)).T, r)


def strand(points: Sequence[Vec], n: int = 0) -> Fn:
    """Round everything within the radius (fourth number) of a line."""
    q = clay.smooth(points, n or (len(points) - 1) * 5 + 1) if len(points) > 2 else np.asarray(points, float)

    def fn(p: Array) -> Array:
        best = np.full(len(p), 9.0)
        for a, b in itertools.pairwise(q):
            d = b[:3] - a[:3]
            t = np.clip((p - a[:3]) @ d / max(d @ d, 1e-12), 0, 1)
            best = np.minimum(best, np.linalg.norm(p - a[:3] - t[:, None] * d, axis=1) - (a[3] + t * (b[3] - a[3])))
        return best
    return fn


def between(axis: int, lo: float, hi: float) -> Fn:
    return lambda p: np.maximum(lo - p[:, axis], p[:, axis] - hi)


def every(*fns: Fn) -> Fn:
    return lambda p: np.max([f(p) for f in fns], 0)


def either(*fns: Fn) -> Fn:
    return lambda p: np.min([f(p) for f in fns], 0)


def grown(fn: Fn, by: float) -> Fn:
    return lambda p: fn(p) - by


def inside(points: Sequence[tuple[float, float]], axes: tuple[int, int] = (2, 1), round_: float = 0.0) -> Fn:
    """A closed outline seen along the third axis. round_: how much its corners are rounded off."""
    q = np.asarray(points, float)
    if round_:
        c = q.mean(0)
        area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        d = np.roll(q, -1, 0) - q
        n = np.stack([-d[:, 1], d[:, 0]], -1) / np.linalg.norm(d, axis=1, keepdims=True) * np.sign(area)
        m = np.roll(n, 1, 0)
        q = q + (n + m) / np.maximum(1 + np.sum(n * m, 1, keepdims=True), 0.3) * round_
        del c

    def fn(p: Array) -> Array:
        a = p[:, list(axes)]
        best, hit = np.full(len(a), 1e9), np.zeros(len(a), bool)
        for u, v in zip(q, np.roll(q, -1, 0)):
            d = v - u
            w = a - u
            t = np.clip(w @ d / (d @ d), 0, 1)
            best = np.minimum(best, np.hypot(*(w - t[:, None] * d).T))
            hit ^= ((u[1] > a[:, 1]) != (v[1] > a[:, 1])) & (a[:, 0] < d[0] * (a[:, 1] - u[1]) / (d[1] if abs(d[1]) > 1e-12 else 1e-12) + u[0])
        return np.where(hit, -best, best) - round_
    return fn


class Sculpt(clay.Clay):
    """Clay whose shapes come back as functions, in the clay's own axes, to be painted."""

    def _own(self, fn: Fn, at: Vec, turn: Array | None) -> Fn:
        r, _, s = self.stack[-1]
        c, m = self.world(at), r if turn is None else r @ turn
        return lambda p: fn((p - c) @ m / s) * s

    def blob(self, at: Vec, r: float | Vec, turn: Array | None = None, k: float = 0.02, mode: str = "add", groove: Callable | None = None) -> Fn:
        r = np.broadcast_to(np.asarray(r, float), 3)
        super().blob(at, r, turn, k, mode, groove)
        return self._own(ball((0, 0, 0), r), at, turn)

    def limb(self, points: Sequence[Vec], k: float = 0.015, mode: str = "add") -> Fn:
        self.tube(points, k, mode)
        _, _, s = self.stack[-1]
        return strand([(*self.world(p[:3]), p[3] * s) for p in points])

    def ring(self, at: Vec, wide: tuple[float, float], r: float | tuple[float, float], turn: Array | None = None, k: float = 0.01) -> Fn:
        """A hoop lying flat: half widths along x and z, thickness r (across, up)."""
        ru, rv = (r, r) if np.isscalar(r) else r

        def one(x: Array, y: Array, z: Array) -> Array:
            a = np.sqrt((x / wide[0]) ** 2 + (z / wide[1]) ** 2) + 1e-6
            near = np.sqrt(x * x + z * z) * (1 - 1 / a)
            q = np.sqrt((near / ru) ** 2 + (y / rv) ** 2)
            return (q - 1) * min(ru, rv)
        self.shape_at(one, at, (wide[0] + ru, rv, wide[1] + ru), turn, k)
        return self._own(lambda p: one(*p.T), at, turn)

    def field(self) -> Field:
        return Field(self.f, self.lo, self.h)


class Field:
    """A solid as distances on a grid."""

    def __init__(self, f: Array, lo: Array, h: float) -> None:
        self.f, self.lo, self.h = np.asarray(f, np.float32), np.asarray(lo, float), h
        self._fine: tuple[Array, Array] | None = None
        self._thin: dict[int, tuple[Array, Array]] = {}

    def at(self, p: Array) -> Array:
        g = np.clip((np.asarray(p, float) - self.lo) / self.h, 0, np.array(self.f.shape) - 1.001)
        i = g.astype(int)
        u = g - i
        out = np.zeros(len(p))
        for c in np.ndindex(2, 2, 2):
            c = np.array(c)
            out += self.f[tuple((i + c).T)] * np.prod(np.where(c, u, 1 - u), 1)
        return out

    def slope(self, p: Array, step: float = 1.0) -> Array:
        e = np.eye(3) * self.h * step
        return np.stack([self.at(p + d) - self.at(p - d) for d in e], -1) / (2 * self.h * step)

    def out(self, p: Array, step: float = 1.2) -> Array:
        g = self.slope(p, step)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)

    def rest(self, p: Array, times: int = 3) -> Array:
        """Points moved onto the surface."""
        p = np.array(p, float)
        for _ in range(times):
            g = self.slope(p, 0.7)
            d = self.at(p)[:, None] * g / np.maximum(np.sum(g * g, 1, keepdims=True), 0.05)
            size = np.linalg.norm(d, axis=1, keepdims=True)
            p -= d * np.minimum(1, 0.8 * self.h / np.maximum(size, 1e-9))
        return p

    def thinned(self, triangles: int, least: int = 60) -> tuple[Array, Array]:
        """Corners and triangles of the surface, about this many."""
        if self._fine is None:
            pad = np.full([n + 2 for n in self.f.shape], 0.2, np.float32)
            pad[1:-1, 1:-1, 1:-1] = self.f
            self._fine = clay.mesh(pad, self.lo - self.h, self.h, least)
        if triangles in self._thin:
            return self._thin[triangles]
        # From the smallest one already thinned that still has faces to spare: the first step is the dear one.
        spare = [n for n in self._thin if n > triangles * 1.02]
        if not spare and len(self._fine[1]) > 40000 > 1.5 * triangles:
            self._thin[24000] = thin(*self._fine, 24000)
            spare = [24000]
        self._thin[triangles] = got = thin(*(self._thin[min(spare)] if spare else self._fine), triangles)
        return got


def thin(v: Array, q: Array, triangles: int) -> tuple[Array, Array]:
    me = bpy.data.meshes.new("thin")
    me.from_pydata(v, [], q.tolist())
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    now = sum(len(p.vertices) - 2 for p in me.polygons)
    mod = ob.modifiers.new("t", "DECIMATE")
    mod.ratio = min(1.0, triangles / max(now, 1))
    mod.use_collapse_triangulate = True
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    got.calc_loop_triangles()
    a, b = np.empty(len(got.vertices) * 3, np.float32), np.empty(len(got.loop_triangles) * 3, np.int32)
    got.vertices.foreach_get("co", a)
    got.loop_triangles.foreach_get("vertices", b)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return a.reshape(-1, 3).astype(float), b.reshape(-1, 3).astype(int)


# --- Cutting faces along painted lines
SPLIT = {0: [(0, 1, 2)], 1: [(0, 3, 2), (3, 1, 2)], 2: [(1, 4, 0), (4, 2, 0)], 4: [(2, 5, 1), (5, 0, 1)], 3: [(3, 1, 4), (0, 3, 4), (0, 4, 2)], 6: [(4, 2, 5), (1, 4, 5), (1, 5, 0)],
         5: [(5, 0, 3), (2, 5, 3), (2, 3, 1)], 7: [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]}
"""How a triangle falls apart when some of its edges (01, 12, 20: bits 1, 2, 4) get a corner in the middle (3, 4, 5)."""


def edges(f: Array) -> tuple[Array, Array]:
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, back = np.unique(e, axis=0, return_inverse=True)
    return u, back.reshape(3, -1).T


def refine(v: Array, f: Array, fn: Fn, size: float, times: int = 6) -> tuple[Array, Array]:
    """Halves edges near the line fn = 0 where the line bends too much for them: a straight edge of paint costs next to nothing, an eye gets its own small faces."""
    s = fn(v)
    for _ in range(times):
        # Only faces the line may touch are looked at.
        long = np.linalg.norm(v[f] - v[np.roll(f, 1, 1)], axis=2).max(1)
        some = np.abs(s[f]).min(1) < long
        some |= (s[f].min(1) < 0) & (s[f].max(1) > 0)
        if not some.any():
            break
        e, _ = edges(f[some])
        a, b = v[e[:, 0]], v[e[:, 1]]
        middle = (a + b) / 2
        mid, long = fn(middle), np.linalg.norm(a - b, axis=1)
        sa, sb = s[e[:, 0]], s[e[:, 1]]
        # A long edge may hide something small beside it; a short one matters only if the line runs through it.
        reach = np.where(long > 3 * size, 0.5, 0.12) * long
        close = (np.minimum(np.minimum(np.abs(mid), np.abs(sa)), np.abs(sb)) < reach) | (sa * sb < 0)
        mark = (long > size * 0.7) & close & (np.abs(mid - (sa + sb) / 2) > size * 0.11)
        if not mark.any():
            break
        v, f = divide(v, f, e[mark], middle[mark])
        s = np.r_[s, mid[mark]]
    return v, f


def divide(v: Array, f: Array, e: Array, points: Array) -> tuple[Array, Array]:
    """Splits the edges e (pairs, lower first) at the points, and the faces along them."""
    n = len(v)
    key = e[:, 0] * n + e[:, 1]
    order = np.argsort(key)
    key = key[order]
    lo, hi = np.minimum(f, np.roll(f, -1, 1)), np.maximum(f, np.roll(f, -1, 1))
    k = lo * n + hi
    at = np.clip(np.searchsorted(key, k), 0, len(key) - 1)
    hit = key[at] == k
    new = np.where(hit, n + order[at], -1)
    six = np.concatenate([f, new], 1)
    code = (hit * np.array([1, 2, 4])).sum(1)
    return np.vstack([v, points]), np.vstack([six[code == c][:, list(t)] for c, many in SPLIT.items() for t in many])


def cut(v: Array, f: Array, fn: Fn, where: Fn | None = None, near: float = 0.28, most: float = 1.0) -> tuple[Array, Array]:
    """Faces cut where fn changes sign (and `where` is negative). Corners closer to the line than `near` of their edge, and than `most` metres, are moved onto it."""
    s = fn(v)
    some = (s[f].min(1) < 0) & (s[f].max(1) > 0)
    if not some.any():
        return v, f
    e, _ = edges(f[some])
    e = e[(s[e[:, 0]] < 0) != (s[e[:, 1]] < 0)]
    a, b = s[e[:, 0]], s[e[:, 1]]
    t = a / (a - b)
    points = v[e[:, 0]] * (1 - t[:, None]) + v[e[:, 1]] * t[:, None]
    if where is not None:
        ok = where(points) < 0
        if not ok.any():
            return v, f
        e, t, points = e[ok], t[ok], points[ok]
    # Each corner goes to the crossing nearest to it, if that is near.
    who, d, to = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([t, 1 - t]), np.vstack([points, points])
    order = np.argsort(-d)
    long = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    order = order[(d[order] < near) & (d[order] * np.r_[long, long][order] < most)]
    v = v.copy()
    v[who[order]], s[who[order]] = to[order], 0
    a, b = s[e[:, 0]], s[e[:, 1]]
    cross = a * b < 0
    if not cross.any():
        return v, f
    e, t = e[cross], (a / np.where(cross, a - b, 1))[cross]
    return divide(v, f, e, v[e[:, 0]] * (1 - t[:, None]) + v[e[:, 1]] * t[:, None])


class Coat(NamedTuple):
    """Paint over whatever is inside fn. size: the shortest edge worth making for its outline, near by; far: whether it is still seen from 14 m off."""

    fn: Fn
    mat: str
    rgb: Sequence[float]
    size: float = 0.02
    far: bool = True
    spine: Sequence[tuple[Fn, Fn | None]] = ()
    """For a line much thinner than the faces: where its middle runs (a function that changes sign there, and one that is negative where that counts)."""
    tone: Fn | None = None
    """How much of its colour it has from place to place."""
    tag: str = ""
    """What `lay`'s wash knows it by."""


def seam(line: Sequence[tuple[float, float]], half: float, axes: tuple[int, int], only: Fn, mat: str, rgb_: Sequence[float]) -> Coat:
    """A thin line along points on a plane (axes: which two), painted wherever `only` is negative."""
    q = np.asarray(line, float)
    ax = list(axes)

    def part(a: Array, b: Array) -> tuple[Fn, Fn]:
        d = (b - a) / np.linalg.norm(b - a)
        long = np.linalg.norm(b - a)
        return (lambda p: (p[:, ax] - a) @ np.array([-d[1], d[0]])), (lambda p: np.maximum(np.abs((p[:, ax] - a) @ d - long / 2) - long / 2 - half, only(p)))
    parts = [part(a, b) for a, b in itertools.pairwise(q)]
    return Coat(lambda p: np.min([np.maximum(np.abs(f(p)) - half, w(p)) for f, w in parts], 0), mat, rgb_, 9, False, parts)


class Fine(Mesh):
    """The kit's mesh, which can also carry normals of its own (zero: worked out from the faces)."""

    crumble = 0.035
    """How far in from the rim of a lump of snow the page may break it up into grains, metres; 0: not at all."""

    def __init__(self) -> None:
        super().__init__()
        self.normals: list[Array] = []

    def rims(self) -> None:
        """Blue in the tint of snow says how far inside its lump a corner lies: 0 at the rim, 0.5 from `crumble` inward or, in a lump too small for that, at its middle (as in tools/trees/heap.py).
        What has no rim, and slivers without an inner corner, stay 0.5: whole."""
        some = [i for i, m in enumerate(self.mats) if m == "snow" and np.ptp(self.tints[i][:, 2]) < 1e-9 and self.tints[i][0, 2] >= 0.5 - 1e-6]
        if not some or not self.crumble:
            return
        v = np.vstack(self.verts)
        # Sheets that close on themselves have their seam twice in the list: corners are told apart by place.
        corner = np.concatenate([self.faces[i] for i in some]).astype(int)
        long = np.array([len(self.faces[i]) for i in some])
        _, first, own = np.unique(np.round(v[corner], 5), axis=0, return_index=True, return_inverse=True)
        own, place = own.reshape(-1), v[corner][first]
        start = np.r_[0, np.cumsum(long)[:-1]]
        a = own
        b = own[np.arange(len(own)) + 1 - np.where(np.isin(np.arange(len(own)) + 1, start + long), np.repeat(long, long), 0)]
        real = a != b
        e, many = np.unique(np.sort(np.stack([a[real], b[real]], -1), 1), axis=0, return_counts=True)
        rim = e[many == 1]
        lump = np.arange(len(place))
        while True:
            least = np.minimum(lump[e[:, 0]], lump[e[:, 1]])
            new = lump.copy()
            np.minimum.at(new, e[:, 0], least)
            np.minimum.at(new, e[:, 1], least)
            if (new == lump).all():
                break
            lump = new
        blue = np.full(len(place), 0.5)
        for k in np.unique(lump[rim[:, 0]]) if len(rim) else []:
            mine, r = np.flatnonzero(lump == k), rim[lump[rim[:, 0]] == k]
            p0, ab = place[r[:, 0]], place[r[:, 1]] - place[r[:, 0]]
            d = np.empty(len(mine))
            for part in np.array_split(np.arange(len(mine)), len(mine) // 400 + 1):
                ap = place[mine[part]][:, None] - p0
                t = np.clip((ap * ab).sum(2) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
                d[part] = np.linalg.norm(ap - t[..., None] * ab, axis=2).min(1)
            if d.max() > 1e-4:
                x = np.clip(d / min(self.crumble, d.max()), 0, 1)
                blue[mine] = 0.5 * x * x * (3 - 2 * x)
        got = blue[own]
        for i, s, n in zip(some, start, long):
            self.tints[i] = np.array(self.tints[i], float)
            # The page reads blue only as this distance and takes the colour's own from red.
            self.tints[i][:, 2] = got[s : s + n]

    def add(self, verts: Array, faces: Sequence[Sequence[int]], mat: str, tint: Sequence[float] | Array = (0.5, 0.5, 0.5, 0.0), uv: Array | None = None, smooth: bool = False) -> None:
        super().add(verts, faces, mat, tint, uv, smooth)
        self.normals += [np.zeros((len(f), 3)) for f in self.faces[len(self.normals):]]

    def bevel_box(self, lo: Vec, hi: Vec, r: float, mat: str, tint: Sequence[float] = (0.5, 0.5, 0.5, 0.0)) -> None:
        """The kit's, with every face looking outward: there some chamfers look in."""
        old = len(self.faces)
        super().bevel_box(lo, hi, r, mat, tint)
        mid = self.world((np.asarray(lo, float) + np.asarray(hi, float)) / 2)
        v, base = self.verts[-1], self.count - len(self.verts[-1])
        for i in range(old, len(self.faces)):
            p = v[[j - base for j in self.faces[i]]]
            if np.cross(p[1] - p[0], p[2] - p[0]) @ (p.mean(0) - mid) < 0:
                self.faces[i], self.uvs[i], self.tints[i] = self.faces[i][::-1], self.uvs[i][::-1], self.tints[i][::-1]

    def triangles_of(self, v: Array, f: Array, mats: Sequence[str], tint: Array, normal: Array) -> None:
        """Smooth triangles: tint (faces, 3, 4), normal for each corner. Textures are laid on from the side each face looks to."""
        m = self.frames[-1]
        turn = m[:3, :3]
        v = v @ turn.T + m[:3, 3]
        normal = normal @ np.linalg.inv(turn)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        p = v[f]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        side = np.abs(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12) + 1e-4).argmax(1)
        uv = p[np.arange(len(f))[:, None, None], np.arange(3)[None, :, None], np.array([[1, 2], [0, 2], [0, 1]])[side][:, None, :]]
        self.faces += [tuple(int(i) + self.count for i in t) for t in f]
        self.uvs += list(uv)
        self.tints += list(np.asarray(tint, float))
        self.mats += list(mats)
        self.smooth += [True] * len(f)
        self.normals += list(normal[f])
        self.verts.append(v)
        self.count += len(v)

    def object(self, name: str) -> bpy.types.Object:
        if name.endswith(".near"):  # Further off the page breaks nothing up.
            self.rims()
        ob = super().object(name)
        n = np.vstack(self.normals)
        if len(n) != len(ob.data.loops):
            raise SystemExit(f"{name}: Blender dropped faces, normals would be off")
        if np.abs(n).sum() > 0:
            ob.data.normals_split_custom_set(n.tolist())
        return ob


def area(p: Array) -> Array:
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def painted(v: Array, f: Array, coats: Sequence[Coat]) -> Array:
    """Which coat lies uppermost on each face; -1 where none does."""
    mid, which = v[f].mean(1), np.full(len(f), -1)
    for i, c in enumerate(coats):
        which[c.fn(mid) < 0] = i
    return which


def lay(m: Fine, field: Field, triangles: int, mat: str = "snow", rgb: Sequence[float] = (0.5, 0.5, 0.5), coats: Sequence[Coat] = (), glow: Callable[[Array, Array], Array] | None = None,
        far: bool = False, wear: float = 0.0, drop: Fn | None = None, shade: Callable[[Array, Array], Array] | None = None, bend: Fn | None = None,
        longest: float = 1e9, wash: Callable[[Array, Array, Array, list[str]], Array] | None = None) -> float:
    """Puts a sculpture into a mesh, in about so many triangles. glow: strength of what is `lit`, from places and normals. drop: faces wholly inside this are left out. shade: multiplies the colour.
    longest: no edge longer than this, where light changes over a flat place.
    bend: moves the surface out by this much, for relief finer than the grid.
    wash: paint that runs from one colour into another, for each corner: gets places, normals, colours (all corners, 3) and the tag of the coat each lies in, gives colours.
    Returns the light given off (see `watts`)."""
    used = [c for c in coats if c.far or not far]
    if used:
        # Painted while its faces are still fine, then thinned out with an eye to the paint.
        start = min(24000, max(6000 if far else 14000, 3 * triangles))
        v, f = field.thinned(start)
        for c in used:
            if not c.spine:
                n = len(v)
                v, f = refine(v, f, c.fn, max(c.size * (1.5 if far else 0.6), field.h))
                v[n:] = field.rest(v[n:], 1)
        for c in used:
            for middle, where in c.spine:
                v, f = cut(v, f, middle, where, 0.15)
            v, f = cut(v, f, c.fn, near=0.02 if c.spine else 0.28, most=0.25 * field.h)
        f = f[area(v[f]) > 1e-10]
        v, f, which = fewer(v, f, painted(v, f, used), triangles, longest=longest * (3 if far else 1))
        v = field.rest(v, 1)
    else:
        v, f = field.thinned(triangles)
        v, which = field.rest(v, 2), np.full(len(f), -1)
    n = field.out(v)
    # Thinning can leave the same face twice, back to back.
    good = np.sort(np.unique(np.sort(f, 1), axis=0, return_index=True)[1])
    f, which = f[good], which[good]
    good = area(v[f]) > 1e-9
    if drop is not None:
        good &= ~(drop(v) < 0)[f].all(1)
    f, which = f[good], which[good]
    mats = [mat, *(c.mat for c in used)]
    names = [mats[i + 1] for i in which]
    colour = np.array([rgb, *(c.rgb[:3] for c in used)], float)[which + 1]
    tint = np.concatenate([np.repeat(colour[:, None], 3, 1), np.full((len(f), 3, 1), wear)], -1)
    if shade is not None:
        tint[..., :3] *= shade(v, n)[f][..., None]
    for i, c in enumerate(used):
        if c.tone is not None:
            tint[which == i, :, :3] *= c.tone(v)[f][which == i][..., None]
    if wash is not None:
        tags = ["", *(c.tag for c in used)]
        tint[..., :3] = np.clip(wash(v[f].reshape(-1, 3), n[f].reshape(-1, 3), tint[..., :3].reshape(-1, 3), [tags[i + 1] for i in np.repeat(which, 3)]), 0, 1).reshape(-1, 3, 3)
    given = 0.0
    lit = np.array([x == "lit" for x in names], bool)
    if glow is not None and lit.any():
        g = np.clip(glow(v, n), 0, 7.9)[f]
        tint[lit, :, 3] = g[lit] / 8
        given = float((area(v[f]) * g.mean(1) * (colour @ (0.2126, 0.7152, 0.0722)))[lit].sum())
    if bend is not None:
        v = v + n * bend(v)[:, None]
    keep, f = np.unique(f, return_inverse=True)
    m.triangles_of(blender(v[keep]), f.reshape(-1, 3), names, tint, blender(n[keep]))
    return given


def watts(given: float) -> float:
    """The lamp, against one of 60 W, that stands for a glowing skin. Twice what the skin itself is painted to give: the skin is held down so that its colours stay colours,
    the snow round it should get what two C7 bulbs behind milky plastic really send out (0.02 to 0.05)."""
    return round(2 * math.pi * given / LIGHT, 4)


def milk(field: Field, bulbs: Sequence[tuple[Vec, float]], soak: float = 0.16, near: float = 0.11, deep: float = 0.03) -> Callable[[Array, Array], Array]:
    """How bright the skin of a hollow plastic figure is: a bulb's light falls off across the hollow, some of it wanders everywhere, and paint and plastic lie thick in the creases.
    bulbs: place and strength. near: the distance at which a bulb counts in full."""
    def fn(p: Array, n: Array) -> Array:
        g = np.zeros(len(p))
        for at, much in bulbs:
            d = p - np.asarray(at, float)
            r = np.linalg.norm(d, axis=1)
            facing = np.clip(np.sum(d * n, 1) / np.maximum(r, 1e-6), 0, 1)
            g += much * (0.45 + 0.55 * facing) / (1 + (r / near) ** 2) * 1.6 + much * soak * np.exp(-r / 0.45)
        crease = np.clip(field.at(p + n * deep) / deep, 0, 1.25)
        tight = np.clip(field.at(p + n * 0.01) / 0.01, 0, 1.1)
        return g * (0.42 + 0.58 * crease) * (0.6 + 0.4 * tight)
    return fn


# --- Snow
def nearest(on: Array) -> tuple[Array, Array, Array]:
    """For each cell of a picture: distance in cells to the nearest one that is on, and which that is."""
    n, m = on.shape
    j = np.arange(m)
    d = np.where(on[:, None, :], (j[:, None] - j[None]) ** 2, 10**9)
    col = d.argmin(2)
    row = np.take_along_axis(d, col[..., None], 2)[..., 0].astype(np.int64)
    i = np.arange(n)
    back = np.empty((n, m), int)
    best = np.empty((n, m))
    for k in range(m):
        e = row[:, k][None] + (i[:, None] - i[None]) ** 2
        back[:, k] = e.argmin(1)
        best[:, k] = e.min(1)
    return np.sqrt(best), back, np.take_along_axis(col, back, 0)


def soft(a: Array, passes: int) -> Array:
    for _ in range(passes):
        for ax in (0, 1):
            n = a.shape[ax]
            p = np.concatenate([np.take(a, [0], ax), a, np.take(a, [-1], ax)], ax)
            a = 0.25 * np.take(p, range(n), ax) + 0.5 * a + 0.25 * np.take(p, range(2, n + 2), ax)
    return a


def settled(field: Field, thick: float, h: float | None = None, round_: float | None = None, lip: float = 0.012, steep: float = 1.0, keep: Callable[[Array, Array, Array], Array] | None = None,
            bumps: float = 0.08, size: float = 0.25, seed: int = 0, sink: float = 0.02, least: float = 0.0, blurs: int = 3, ragged: float = 0.0) -> Field:
    """A night's snow on a sculpture: thick where it looks up, rounded off at every edge and hanging a little over, gone where the ground under it is steeper than `steep`.
    keep(x, z, y): how much of the thickness stays, 0 to 1, for places where it slid off. round_: how far in from an edge it reaches its full thickness.
    least: patches narrower than this do not hold snow. ragged: how far in its edge has broken off here and there, metres."""
    h = h or field.h
    lo = field.lo.copy()
    hi = lo + (np.array(field.f.shape) - 1) * field.h
    x, z = np.arange(lo[0] - 3 * h, hi[0] + 3 * h, h), np.arange(lo[2] - 3 * h, hi[2] + 3 * h, h)
    # The uppermost surface over each spot.
    ix, iz = np.clip(np.round((x - lo[0]) / field.h).astype(int), 0, field.f.shape[0] - 1), np.clip(np.round((z - lo[2]) / field.h).astype(int), 0, field.f.shape[2] - 1)
    col = field.f[ix][:, :, iz].transpose(0, 2, 1)
    solid = col < 0
    any_ = solid.any(2)
    top = col.shape[2] - 1 - solid[..., ::-1].argmax(2)
    up = np.minimum(top + 1, col.shape[2] - 1)
    a, b = np.take_along_axis(col, top[..., None], 2)[..., 0], np.take_along_axis(col, up[..., None], 2)[..., 0]
    height = np.where(any_, lo[1] + (top + np.clip(a / np.minimum(a - b, -1e-6), 0, 1)) * field.h, 0.0)
    _, r, c = nearest(any_)
    height = height[r, c]
    g = np.hypot(*np.gradient(soft(height, max(1, round(0.012 / h))), h))
    gx, gz = np.meshgrid(x, z, indexing="ij")
    much = np.ones_like(height) if keep is None else np.clip(keep(gx, gz, height), 0, 1)
    on = any_ & (g < steep) & (much > 0.03)
    if least:
        away, _, _ = nearest(~on)
        core = away * h > least / 2
        far_, _, _ = nearest(core) if core.any() else (np.full_like(height, 1e9), 0, 0)
        on &= far_ * h < least / 2 + h
    if not on.any():
        raise ValueError("no snow stays on this")
    out_, r, c = nearest(on)
    in_, _, _ = nearest(~on)
    height = np.where(on, height, height[r, c])
    much = np.where(on, much, much[r, c])
    e = np.where(on, in_ - 0.5, 0.5 - out_) * h + lip
    rng = np.random.default_rng(seed)
    lumps = clay.noise((len(x), len(z), 1), size, h, rng)[..., 0] + 0.45 * clay.noise((len(x), len(z), 1), size * 0.36, h, rng)[..., 0]
    if ragged:
        torn = clay.noise((len(x), len(z), 1), 0.34, h, rng)[..., 0] + 0.6 * clay.noise((len(x), len(z), 1), 0.11, h, rng)[..., 0]
        e = e - ragged * np.clip(torn + 0.25, 0, 1.3)
    much = soft(much, 2)
    full = thick * much * (1 + bumps * lumps)
    rim = np.maximum(round_ or thick * 1.0, 1e-3) * np.clip(much, 0.35, 1)
    t = np.clip(e / rim, 0, 1)
    deep = full * np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))
    height = np.where(on, height, height - 0.3 * out_ * h)
    y0, y1 = height[on].min() - sink - 3 * h, (height + deep)[on].max() + 4 * h
    y = np.arange(y0, y1, h)
    Y = y[None, :, None]
    f = np.maximum(Y - (height + deep)[:, None], (height - sink)[:, None] - Y)
    f = np.maximum(f, np.where(e < 0, -e, -e * 0.8)[:, None])
    f = clay.blur(np.clip(f, -6 * h, 6 * h).astype(np.float32), blurs)
    return Field(f, np.array([x[0], y[0], z[0]]), h)


def snowed(m: Fine, on: Field, triangles: int, snow: Field, far: bool = False, **more: object) -> None:
    """Lays settled snow, without the faces hidden in what it lies on."""
    lay(m, snow, triangles, "snow", drop=lambda p: on.at(p) + 0.6 * on.h, far=far, **more)


def rough(shape: Sculpt, amount: float, cells: float, seed: int, low: float = -1e9) -> None:
    """Lumps the whole surface."""
    n = clay.noise(shape.shape, cells, shape.h, np.random.default_rng(seed)) * amount
    if low > -1e9:
        n = n * np.clip((shape.axes()[1] - low) / 0.05, 0, 1)
    shape.f = shape.f + n


def both(a: Asset, draw: Callable[[Fine, bool], None], crumble: float | None = None) -> Asset:
    """Fills near and far with the same hand. crumble: how far in from its rim snow may break up into grains; 0 keeps every outline."""
    a.near, a.far = Fine(), Fine()
    if crumble is not None:
        a.near.crumble = a.far.crumble = crumble
    draw(a.near, False)
    draw(a.far, True)
    return a


def cord(m: Fine, points: Sequence[Vec], r: float = 0.0045, color: str = "#e8e4d6", far: bool = False) -> None:
    """An outdoor cord over the snow; points in the kit's axes, smoothed."""
    p = clay.smooth(points, (len(points) - 1) * (3 if far else 7) + 1)
    m.tube(p, r, "rubber", 3 if far else 6, plain(color, "rubber"), caps=not far)


def plain(color: str, mat: str = "plastic") -> tuple[float, ...]:
    return srgb(color, mat)


def rgb(color: str, mat: str = "plastic") -> tuple[float, ...]:
    return srgb(color, mat)[:3]


__all__ = [
    "WARM",
    "Array",
    "Asset",
    "Coat",
    "Field",
    "Fine",
    "Fn",
    "Sculpt",
    "Vec",
    "area",
    "ball",
    "between",
    "blender",
    "both",
    "clay",
    "cord",
    "cut",
    "either",
    "every",
    "grown",
    "inside",
    "lay",
    "math",
    "milk",
    "nearest",
    "np",
    "plain",
    "rgb",
    "rough",
    "seam",
    "settled",
    "snowed",
    "soft",
    "srgb",
    "strand",
    "watts",
]
