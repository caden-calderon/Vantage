"""Sheets over furniture, as people put them who mean to come back: bed linen, each another one, let fall by its weight on the shape that stands under it (tools/kit/drape.py works out how). What is hidden is not built, only its shape is
used; whoever lifts a hem would find nothing. Also here: soles in the dust, drops of water, dry leaves."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import bpy
import numpy as np
from drape import fall, rounder
from gcloth import bulk, outward, show
from kit import PLAIN, Mesh, Tint, srgb
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from things import at, dim

LINEN: dict[str, tuple[Tint, Tint, str]] = {
    # ground, second colour, how it is woven: plain, a band of stripes along the hem, stripes all over, checks
    "white": (srgb("#c9c4b6", "cloth_plain"), srgb("#c9c4b6", "cloth_plain"), "plain"), "band": (srgb("#c6c2b6", "cloth_plain"), srgb("#6f86a0", "cloth_plain"), "band"), "ticking": (srgb("#c4bda8", "cloth_plain"), srgb("#8a8f98", "cloth_plain"), "stripes"),
    "rose": (srgb("#c3aca2", "cloth_plain"), srgb("#c3aca2", "cloth_plain"), "plain"), "green": (srgb("#b3b9a4", "cloth_plain"), srgb("#8f9c80", "cloth_plain"), "plain"), "cream": (srgb("#c6b996", "cloth_plain"), srgb("#c6b996", "cloth_plain"), "plain"),
}


FOLDS = (8, 7)
"""So many cells lie between two creases: they were folded small, and lay in a cupboard for years."""


def woven_as(name: str, nu: int, nv: int) -> Callable[[int, int], Tint]:
    a, b, how = LINEN[name]

    def hue(i: int, j: int) -> Tint:
        k = 1 + 0.02 * math.sin(i * 3.1 + j * 1.7)
        for c, n in ((i, FOLDS[0]), (j, FOLDS[1])):  # either side of a crease: one catches the light, one has a grey line in it
            k *= 0.955 if c % n == n - 1 else 1.02 if c % n == 0 and c else 1.0
        if how == "band":
            e = min(i, j, nu - 1 - i, nv - 1 - j)
            return dim(b if e in (2, 4) else a, k)
        if how == "stripes":
            return dim(b if i % 3 == 0 else a, k)
        if how == "checks":
            return dim(b if (i % 4 == 0) != (j % 4 == 0) else dim(b, 0.85) if i % 4 == 0 else a, k)
        return dim(a, k)

    return hue


def clear_of(x: np.ndarray, tree: BVHTree, gap: float, times: int = 3) -> np.ndarray:
    """A sheet moved out of what it lies on: every point of it at least gap from its surface, its neighbours drawn along a little."""
    x = x.copy()
    for k in range(times):
        push = np.zeros_like(x)
        for i in np.ndindex(x.shape[:2]):
            at_, way, _, far = tree.find_nearest(Vector(x[i]), 0.11)
            if at_ is not None:
                deep = gap - (np.array(x[i]) - np.array(at_)) @ np.array(way)
                if 0 < deep < 0.11 and (far < 0.09 or deep > gap):
                    push[i] = np.array(way) * deep
        if k < times - 1:  # not a dent for each point, but one soft shape
            big = np.linalg.norm(push, axis=-1, keepdims=True)
            near = np.zeros_like(push)
            near[1:-1, 1:-1] = (push[:-2, 1:-1] + push[2:, 1:-1] + push[1:-1, :-2] + push[1:-1, 2:]) / 4
            push = np.where(big > 1e-6, push, near * 0.7)
        x += push
    return x


def lay_down(p: Mesh, x: np.ndarray, rest: np.ndarray, linen: str, cell: tuple[float, float], thick: float, back: bool, mm: float, tree: BVHTree, gap: float, most: int) -> None:
    """A fallen sheet in the mesh, its folds round within mm millimetres. A stripe stays where it was woven: what has none is thinned to `most` triangles, which then lie where it bends."""
    ni, nj = x.shape[1] - 2, x.shape[0] - 2
    hue = woven_as(linen, ni + 1, nj + 1)
    x, rest = rounder(x, rest, mm=mm)
    x = clear_of(x, tree, gap) if gap else x
    if LINEN[linen][2] != "plain" or not most:
        u, v = (rest[0, 1:, 0] + rest[0, :-1, 0]) / 2 / cell[0], (rest[1:, 0, 1] + rest[:-1, 0, 1]) / 2 / cell[1]
        show(p, x, rest, "cloth_plain", hue=lambda i, j: hue(min(ni, int(u[i])), min(nj, int(v[j]))), thick=thick, back=back)
        return
    nv, nu = x.shape[:2]
    me = bpy.data.meshes.new("sheet")
    me.from_pydata(x.reshape(-1, 3).tolist(), [], [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)])
    vert = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vert)
    me.uv_layers.new(name="flat").data.foreach_set("uv", rest.reshape(-1, 2)[vert].astype(np.float32).ravel())
    ob = bpy.data.objects.new("sheet", me)
    bpy.context.scene.collection.objects.link(ob)
    thin = ob.modifiers.new("thin", "DECIMATE")
    thin.ratio, thin.use_collapse_triangulate = min(1.0, most / (2 * (nv - 1) * (nu - 1))), True
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    co, vert, uv = np.empty(len(got.vertices) * 3, np.float32), np.empty(len(got.loops), np.int32), np.empty(len(got.loops) * 2, np.float32)
    got.vertices.foreach_get("co", co)
    got.loops.foreach_get("vertex_index", vert)
    got.uv_layers[0].data.foreach_get("uv", uv)
    ob.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    co, tri, flat = co.reshape(-1, 3).astype(float), vert.reshape(-1, 3), np.zeros((len(co) // 3, 2))
    flat[vert] = uv.reshape(-1, 2)
    mid, first = flat[tri].mean(1) / cell, len(p.faces)
    p.add(co, tri, "cloth_plain", PLAIN, flat, True)
    if back:
        way, each = np.zeros_like(co), np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
        for k in range(3):
            np.add.at(way, tri[:, k], each)
        p.add(co - way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12) * thick, tri[:, ::-1], "cloth_plain", PLAIN, flat, True)
    for k, (a, b) in enumerate(np.vstack([mid] * (1 + back))):
        p.tints[first + k] = np.tile(np.asarray(hue(int(np.clip(a, 0, ni)), int(np.clip(b, 0, nj))), float), (3, 1))


def covered(p: Mesh, shape: Callable[[Mesh], None], size: tuple[float, float], high: float, linen: str, *, at_: tuple[float, float] = (0, 0), turn: float = 0.0, cell: float = 0.062, seed: int = 0, seconds: float = 2.0, stiff: float = 0.2, floor: float | None = 0.0,
            back: bool = False, slack: float = 1.0, spread: Callable[[np.ndarray], np.ndarray] | None = None, rub: float = 0.6, wall: float | None = None, gap: float = 0.007, mm: float = 1.5, most: int = 7000, tidy: bool = True, held: float = 0.0) -> np.ndarray:
    """A sheet of this size, let go flat at `high` over at_, turned by so many degrees, on what shape(mesh) builds in the frame that is current; it comes to lie on the floor all round. spread: moves the points it starts from; wall: nothing of it goes past this y, and what would hangs down before it from the start; gap: how far its middle stays from what it lies on, more where that is round; mm: how far off a true fold it may be; most: triangles of a plain one; tidy: moved out of the shape once more when it lies. Gives where it lies."""
    m = Mesh()
    shape(m)
    w, d = size
    nu, nv = round(w / cell), round(d / cell)
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, nu + 1), np.linspace(-0.5, 0.5, nv + 1))
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    q = np.stack([at_[0] + u * w * c - v * d * s, at_[1] + u * w * s + v * d * c, np.full(u.shape, high) + 0.004 * np.sin(u * 19 + seed) * np.sin(v * 17)], -1)
    if wall is not None and spread is None:
        over = np.maximum(q[..., 1] - wall + 0.02, 0)
        q[..., 1], q[..., 2] = q[..., 1] - over, q[..., 2] - over
    if spread:
        q = spread(q)
    rest = np.stack([(u + 0.5) * w, (v + 0.5) * d], -1) * slack
    under = bulk(m)
    pins = np.zeros(u.shape, bool)
    if held:  # its back edge stays where it was tucked in, along the wall, for so far to either side
        pins[-1] = np.abs(q[-1, :, 0]) <= held
    x = fall(q, rest, pins, onto=under, floor=floor, wall=wall, seconds=seconds, stiff=stiff, thick=gap, rub=rub, rounds=12, seed=seed)
    ridge = (np.arange(nu + 1) % FOLDS[0] == 0) * np.where(np.arange(nu + 1) // FOLDS[0] % 2, 1, -1) * 0.004, (np.arange(nv + 1) % FOLDS[1] == 0) * np.where(np.arange(nv + 1) // FOLDS[1] % 2, 1, -1) * 0.004
    x = x + outward(x) * np.maximum(ridge[0][None, :] + ridge[1][:, None], -0.004)[..., None]
    lay_down(p, x, rest, linen, (w * slack / nu, d * slack / nv), 0.003, back, mm, BVHTree.FromPolygons([Vector(v) for v in under[0]], under[1], epsilon=0.0), gap + 0.005 if tidy else 0.0, most)
    return x


def on_a_sofa(w: float, back: tuple[float, float], arm: float, seat: float, front: float) -> Callable[[np.ndarray], np.ndarray]:
    """Where a sheet starts that somebody has pushed into the seat with both hands: it follows a sofa's outline, w wide over the arms, its back from back[0] to back[1] and 0.85 high, the seat ending at y -front."""

    def along(s: np.ndarray, way: Sequence[tuple[float, float]], zero: float) -> tuple[np.ndarray, np.ndarray]:
        q = np.array(way)
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        return np.interp(s + zero, run, q[:, 0]), np.interp(s + zero, run, q[:, 1])

    def start(q: np.ndarray) -> np.ndarray:
        h, top, side = w / 2 + 0.03, 0.88, 0.66
        across = [(-3, 0), (-h, 0), (-h, side), (-h + arm + 0.05, side), (-h + arm + 0.08, seat), (h - arm - 0.08, seat), (h - arm - 0.05, side), (h, side), (h, 0), (3, 0)]
        n = np.hypot(*np.diff(np.array(across), axis=0).T).sum() / 2
        x, zx = along(q[..., 0], across, n)
        deep = [(back[1] + 0.03, 0.2), (back[1] + 0.03, top), (back[0] - 0.02, top), (back[0] - 0.06, seat), (-front - 0.03, seat), (-front - 0.05, 0), (-front - 3, 0)]
        y, zy = along(-(q[..., 1] - q[..., 1].max()), deep, 0.0)
        out, before = np.clip(zx / side, 0, 1) * (np.abs(x) > h - 0.001) + (np.abs(x) <= h - 0.001), np.clip(zy / seat, 0, 1) * (y < -front - 0.02) + (y >= -front - 0.02)
        high = np.where(y > back[0] - 0.03, np.maximum(zy, 0.2), np.where(np.abs(x) > h - arm - 0.06, side, seat))
        both = np.minimum(np.where(np.abs(x) > h - 0.001, side - zx, 0), np.where(y < -front - 0.02, seat - zy, 0)).clip(0)  # what is over at the two front corners stands out, or it would be pushed through itself
        return np.stack([x + np.sign(x) * 0.42 * both, y - 0.42 * both, high * np.minimum(out, before) + 0.03], -1)

    return start


def round_a_box(hx: float, hy: float, top: float) -> Callable[[np.ndarray], np.ndarray]:
    """Where a sheet starts that is laid over something and let go at its corners: level over 2 hx by 2 hy, then straight down, flaring at the corners. A hem that has to fall a metre would pull the rest of it through what stands under it."""

    def start(q: np.ndarray) -> np.ndarray:
        ex, ey = np.maximum(np.abs(q[..., 0]) - hx, 0), np.maximum(np.abs(q[..., 1]) - hy, 0)
        both, most = np.minimum(ex, ey), np.maximum(ex, ey)
        out = lambda v, h, e: np.sign(v) * (np.minimum(np.abs(v), h) + 0.10 * e + 0.45 * both)
        return np.stack([out(q[..., 0], hx, ex), out(q[..., 1], hy, ey), np.maximum(top - most * 0.98, 0.012) + (q[..., 2] - q[..., 2].mean())], -1)

    return start


def hidden(boxes: Sequence[tuple[Sequence[float], Sequence[float], float]]) -> Callable[[Mesh], None]:
    """A shape of round-edged boxes: from, to, how round."""

    def build(m: Mesh) -> None:
        for lo, hi, r in boxes:
            m.bevel_box(lo, hi, r, "paint")

    return build


def stands(p: Mesh, boxes: Sequence[tuple[Sequence[float], Sequence[float], float]], mat: str, tint: Tint, small: float = 0.022) -> None:
    """The same boxes, a little smaller, plain and dark: what one sees of the thing where a hem has caught on something."""
    for lo, hi, _ in boxes:
        p.box([v + small for v in lo[:2]] + [max(lo[2], 0.02)], [v - small for v in hi], mat, tint)


def sole(p: Mesh, x: float, y: float, yaw: float, right: bool, tint: Tint, mat: str = "oak", z: float = 0.0011, k: float = 1.0) -> None:
    """Where a shoe took the dust with it: the ball of the foot, the heel. It goes toward yaw (0 is +y)."""
    s = 1 if right else -1
    with at(p, (x, y, z), yaw, scale=(s * k, k, 1)):
        ball = [(-0.036, -0.012), (-0.032, -0.03), (0.026, -0.03), (0.036, -0.004), (0.046, 0.045), (0.043, 0.085), (0.026, 0.118), (0.0, 0.129), (-0.024, 0.115), (-0.038, 0.08), (-0.043, 0.035)]
        heel = [(-0.029, -0.138), (-0.018, -0.152), (0.008, -0.153), (0.023, -0.138), (0.026, -0.085), (-0.03, -0.085)]
        for q in (ball, heel):
            area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, [*q[1:], q[0]], strict=True))
            p.poly([(a, b, 0) for a, b in (q if area > 0 else q[::-1])], mat, tint)


def walked(p: Mesh, way: Sequence[tuple[float, float]], tint: Tint, mat: str, stride: float = 0.62, first: bool = True, skip: Callable[[float, float], bool] = lambda x, y: False) -> None:
    """Soles along a way, left and right."""
    q = np.array(way, float)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(1, int(run[-1] / stride))
    for i in range(n + 1):
        d = min(run[-1] - 1e-6, i * stride)
        j = int(np.searchsorted(run, d, "right")) - 1
        t = (d - run[j]) / (run[j + 1] - run[j])
        c, w = q[j] + (q[j + 1] - q[j]) * t, (q[j + 1] - q[j]) / (run[j + 1] - run[j])
        right = (i % 2 == 0) == first
        side = np.array([w[1], -w[0]]) * (0.075 if right else -0.075)
        x, y = c + side
        if not skip(x, y):
            sole(p, float(x), float(y), math.degrees(math.atan2(-w[0], w[1])) + (-5 if right else 5) + 4 * math.sin(i * 2.7), right, tint, mat)


def drop(p: Mesh, x: float, y: float, z: float, r: float, flat: float = 0.55) -> None:
    """Water, a bead of it."""
    prof = [(r, 0), (r * 0.98, r * flat * 0.35), (r * 0.78, r * flat * 0.72), (r * 0.4, r * flat * 0.96), (0.00002, r * flat)]
    p.lathe(prof, "ice", 10, (x, y, z), (0.62, 0.62, 0.62, 0))


def dry_leaf(p: Mesh, base: Sequence[float], yaw: float, long: float, wide: float, droop: float, tint: Tint, seed: int = 0, up: float = 0.4, n: int = 5) -> None:
    """A leaf that has let go: it rises a little from its stalk, hangs, rolls its edges in toward the midrib. up: the slope it starts with; droop: how far it turns over, radians."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, n + 1)
    turn = up - droop * s**0.8
    step = long / n
    x = np.r_[0, np.cumsum(np.cos(turn[:-1]) * step)]
    z = np.r_[0, np.cumsum(np.sin(turn[:-1]) * step)]
    half = wide / 2 * np.sin(np.pi * np.clip(0.07 + 0.93 * s, 0, 1)) ** 0.7 * (1 - 0.25 * s)
    roll = 0.5 + 1.5 * s + rng.uniform(-0.2, 0.4)
    c, w = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rows = []
    for g in (-1, -0.5, 0, 0.5, 1):
        side = g * half * np.cos(roll * abs(g) * 0.6)
        lift = np.abs(g) * half * np.sin(roll * abs(g) * 0.6) + 0.002 * np.sin(s * 14 + g * 3 + seed)
        a = x - lift * np.sin(turn)
        b = z + lift * np.cos(turn)
        rows.append(np.c_[base[0] + a * c - side * w, base[1] + a * w + side * c, base[2] + b])
    v = np.stack(rows, 1).reshape(-1, 3)
    f = [(i * 5 + j, i * 5 + 5 + j, i * 5 + 6 + j, i * 5 + 1 + j) for i in range(n) for j in range(4)]
    t = np.array([[*(q * (0.8 + 0.35 * (j == 2) + 0.12 * math.sin(i * 2 + j + seed)) for q in tint[:3]), 0.0] for i in range(n + 1) for j in range(5)])
    p.add(v, f, "paper", t, smooth=True)
    p.add(v - (0, 0, 0.0006), [q[::-1] for q in f], "paper", t * (0.78, 0.78, 0.78, 1), smooth=True)
