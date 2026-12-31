"""What children made of snow: snowmen, each somebody, a fort, angels.

The snow of a snowman is one sculpture, thinned twice: the head in small faces, what is below the scarf in large ones. Hats, scarves, coal and sticks are sheets and tubes with normals of their own.
What has fallen since is found from above, over everything that was put on: `tops`, then `settled`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import bpy
from drape import shapes
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pieces import mitten, soft_box
from shape import (
    Asset,
    Field,
    Fine,
    Fn,
    Sculpt,
    Vec,
    blender,
    both,
    clay,
    cut,
    divide,
    edges,
    lay,
    np,
    plain,
    rough,
    settled,
    snowed,
    soft,
    strand,
    thin,
)
from things import leaf_lines, ridge

COAL = "#1b1a1c"
CARROT = "#d8641c"
STICK = (0.42, 0.36, 0.32, 0.0)
Array = np.ndarray
Tint = tuple[float, ...]
TURN = 2 * np.pi


def blender_(p: Array) -> Array:
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], -1)


def unit(v: Array) -> Array:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Place(NamedTuple):
    """Where a head or a hat is and how it is turned; page axes, its own y up."""

    at: Array
    turn: Array

    def out(self, p: Array) -> Array:
        return self.at + np.asarray(p, float) @ self.turn.T

    def way(self, d: Vec) -> Array:
        return self.turn @ np.asarray(d, float)

    def up(self, by: float, turn: Array | None = None) -> Place:
        return Place(self.at + self.turn[:, 1] * by, self.turn if turn is None else self.turn @ turn)


def place(at: Vec, **turn: float) -> Place:
    return Place(np.asarray(at, float), clay.rotation(**turn))


# --- Snow that was rolled
class Snow(Field):
    """The snow of one snowman, and what was pressed into it: (where, which way out, how wide, how high the rim round it)."""

    def __init__(self, c: Sculpt) -> None:
        super().__init__(c.f, c.lo, c.h)
        self.sockets: list[tuple[Array, Array, float, float]] = []


def ball(c: Sculpt, at: Vec, r: Vec, turn: Array | None = None, k: float = 0.03) -> None:
    """Not a ball: a drum with round shoulders, as rolling makes it, sunk by its own weight: flat below, widest under its middle."""
    r = np.asarray(r, float)

    def one(x: Array, y: Array, z: Array) -> Array:
        w = 1 - 0.09 * y / r[1]
        x, z, y = x / w, z / w, np.where(y < 0, y * 1.1, y)
        a = ((np.abs(x) / r[0]) ** 2.3 + (np.abs(y) / r[1]) ** 2.3 + (np.abs(z) / r[2]) ** 2.3) ** (1 / 2.3)
        b = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
        return a * (a - 1) / np.maximum(b, 1e-6)
    c.shape_at(one, at, r * 1.12, turn, k)


def rolled(c: Sculpt, at: Vec, r: Vec, seed: int, high: float = 0.013, bands: float = 3.3) -> Field:
    """The marks of rolling: a ball picks the lawn's snow up in strips, one lapped over the last, so a ragged step winds round it from one cheek to the other. at, r: the ball's, page axes.
    Gives how far from the nearest lap's edge a place is, in turns: there the lawn came up with it."""
    rng = np.random.default_rng(seed)
    x, y, z = c.axes()
    d = np.stack(np.broadcast_arrays((x - at[0]) / r[0], (y - at[1]) / r[1], (z - at[2]) / r[2]), -1).astype(np.float32)
    far = np.linalg.norm(d, axis=-1)
    axis = unit(np.array([1.0, rng.uniform(-0.35, 0.35), rng.uniform(-0.6, 0.6)]))
    u = unit(np.cross(axis, (0, 1.0, 0)))
    w = np.cross(axis, u)
    d /= np.maximum(far, 1e-3)[..., None]
    turn = np.arctan2(d @ w.astype(np.float32), d @ u.astype(np.float32)) / TURN
    lap = (d @ axis.astype(np.float32)) * bands / 2 + turn + rng.uniform() + 0.13 * clay.noise(c.shape, 0.11, c.h, rng) + 0.05 * clay.noise(c.shape, 0.04, c.h, rng)
    lap = lap - np.floor(lap)
    # Only on this ball's own skin, and not where it was pressed onto the next.
    mine = np.clip((far - 0.8) / 0.12, 0, 1) * np.clip((1.22 - far) / 0.12, 0, 1)
    # Its thickness grows over the whole turn, then breaks off within a finger's width.
    step = np.where(lap < 0.8, lap / 0.8, (1 - lap) / 0.2)
    c.f = (c.f - high * (step - 0.5) * mine * np.clip(0.55 + 0.75 * clay.noise(c.shape, 0.24, c.h, rng), 0, 1.3)).astype(np.float32)
    return Field(np.minimum(np.abs(lap - 0.9), 1 - np.abs(lap - 0.9)) + 9 * (mine < 0.3), c.lo, c.h)


def packed(c: Sculpt, seed: int, lumps: float = 0.012) -> Snow:
    """Broad dents from being rolled, small lumps from being patted."""
    rough(c, lumps, 0.17, seed)
    rough(c, lumps * 0.75, 0.07, seed + 1)
    rough(c, lumps * 0.4, 0.034, seed + 2)
    return Snow(c)


def trodden(c: Sculpt, r: tuple[float, float], seed: int, tall: float = 0.055, wide: float = 0.12) -> None:
    """What was scraped up round the foot and stamped down again: a low bank, here a hand wide and there gone, so that the ball itself stands in the lawn; the flat dents of boots in it."""
    rng = np.random.default_rng(seed)
    x, y, z = c.axes()
    out = (np.sqrt((x / r[0]) ** 2 + (z / r[1]) ** 2) - 0.9) * min(r)
    flat = (c.shape[0], 1, c.shape[2])
    big, small = clay.noise(flat, 0.16, c.h, rng), clay.noise(flat, 0.055, c.h, rng)
    away = np.clip(1 - out / (wide * (1 + 0.5 * big)), 0, 1.15)
    gone = np.clip(0.55 + 1.3 * clay.noise(flat, 0.3, c.h, rng) + 0.4 * big, 0, 1.2)
    high = tall * gone * away**1.7 * (1 + 0.35 * big + 0.4 * small * np.clip(away * 3, 0, 1)) - 0.018 - 0.6 * np.maximum(out - 0.1, 0)
    for t in rng.uniform(0, TURN, 4):
        a, b = x - np.sin(t) * r[0] * 1.2, z - np.cos(t) * r[1] * 1.2
        turn = t + 1.4
        along, wide = a * np.sin(turn) + b * np.cos(turn), a * np.cos(turn) - b * np.sin(turn)
        high = high - 0.03 * np.clip(1.6 - 1.6 * ((along / 0.12) ** 2 + (wide / 0.05) ** 2), 0, 1) * np.clip(high / 0.03, 0, 1)
    c._mix((slice(None),) * 3, ((y - high) * 0.75).astype(np.float32), 0.05, "add")


def patted(c: Sculpt, y: float, r: tuple[float, float], at: tuple[float, float], n: int, seed: int, size: float = 1.0) -> None:
    """Where one ball sits on another: snow pushed into the joint by hand and smeared up and down, four fingers at a time. r: how wide the neck is there, along x and z."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        t = (k + rng.uniform(-0.38, 0.38)) / n * TURN
        out = np.array([np.sin(t), 0, np.cos(t)])
        p = np.array([at[0], y, at[1]]) + out * (r[0], 0, r[1])
        c.blob(tuple(p + (0, rng.uniform(-0.02, 0.02), 0)), (rng.uniform(0.05, 0.1) * size, rng.uniform(0.035, 0.055) * size, rng.uniform(0.02, 0.034) * size), clay.rotation(yaw=float(np.degrees(t)), roll=rng.uniform(-25, 25)), k=0.05 * size)
        if k % 2 or size < 0.7:
            continue
        side = np.array([np.cos(t), 0, -np.sin(t)])
        lean = rng.uniform(-0.03, 0.03)
        for j in range(4):  # the fingers' grooves
            q = p + side * (j - 1.5) * 0.021
            a = c.skin(tuple(q * (0.55, 1, 0.55)), tuple(out + (0, 0.12, 0)))
            b = a - (0, 0.055 + 0.012 * (j in (1, 2)), 0) + side * lean + out * 0.012
            c.limb([(*(a + out * 0.004), 0.006), (*((a + b) / 2 + out * 0.004), 0.0105), (*(b + out * 0.006), 0.007)], 0.008, "carve")


def pressed(c: Sculpt, from_: Vec, way: Vec, size: float = 1.0, turn: float = 0.0, thumb: int = 1) -> None:
    """The print of a hand that patted the snow firm: palm, four fingers, a thumb. size 1: a grown-up's. turn: of the fingers from straight up, radians. thumb: at which side."""
    q = c.skin(from_, way)
    out = unit(np.asarray(way, float))
    side = unit(np.cross((0, 1.0, 0), out))
    up = np.cross(out, side)
    up, side = np.cos(turn) * up + np.sin(turn) * side, np.cos(turn) * side - np.sin(turn) * up
    c.blob(tuple(q + out * 0.006), (0.043 * size, 0.047 * size, 0.017), np.stack([side, up, out], -1), k=0.014, mode="carve")

    def finger(a: Array, b: Array, r: float) -> None:
        on = [c.skin(tuple(p - out * 0.09), tuple(out)) for p in (a, (a + b) / 2, b)]
        if max(abs((p - q) @ out) for p in on) < 0.03 * size + 0.004:  # not where the ball curves away under the hand: there it would dig a tunnel
            c.limb([(*(p + out * r * 0.55), r) for p in on], 0.007, "carve")
    for j, long in enumerate((0.058, 0.072, 0.075, 0.062)):
        a = q + side * (j - 1.5) * 0.023 * size * thumb * -1 + up * 0.042 * size
        finger(a, a + (up * long + side * (j - 1.5) * -0.006 * thumb) * size, 0.0105 * size**0.6)
    a = q + side * thumb * 0.04 * size - up * 0.012 * size
    finger(a, a + (side * thumb * 0.045 + up * 0.032) * size, 0.012 * size**0.6)


def thinner(v: Array, t: Array, triangles: int, dear: Array) -> tuple[Array, Array]:
    """Thinned out, but where `dear` (0 to 1, for each corner) only after everything else: small faces for a head, large ones for a back."""
    me = bpy.data.meshes.new("thin")
    me.from_pydata(v, [], t.tolist())
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    group = ob.vertex_groups.new(name="dear")
    for k in range(11):
        group.add(np.flatnonzero(np.round(dear * 10) == k).tolist(), k / 10, "REPLACE")
    mod = ob.modifiers.new("t", "DECIMATE")
    mod.ratio, mod.use_collapse_triangulate = min(1.0, triangles / len(t)), True
    mod.vertex_group, mod.vertex_group_factor, mod.invert_vertex_group = "dear", 0.0001, True
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    got.calc_loop_triangles()
    v, t = np.array([p.co for p in got.vertices]), np.array([p.vertices[:] for p in got.loop_triangles])
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return v, t


def body(m: Fine, f: Snow, far: bool, many: tuple[int, int], neck: float | None, hidden: Fn | None = None, laps: Sequence[Field] = ()) -> range:
    """After everything that is pressed into it. many: triangles near and far. neck: above it the faces are small; None: small everywhere. hidden: negative where a hat covers it. Gives its faces.
    Snow is a touch darker where it was pressed in, and where the lawn came up with it; round a thing pushed into it, it gave way and stands in a low wall."""
    first = len(m.faces)

    def shade(p: Array, n: Array) -> Array:
        got = 0.7 + 0.3 * np.clip(f.at(p + n * 0.035) / 0.035, 0, 1)
        for e in laps:
            got = got * (1 - 0.13 * np.exp(-((e.at(p) / 0.06) ** 2)))
        return got
    if far:
        lay(m, f, many[1], "snow", far=True, shade=shade, drop=hidden)
        return range(first, len(m.faces))
    v, t = f.thinned(24000)
    if neck is None:
        v, t = f.thinned(many[0])
    else:
        v, t = thinner(v, t, many[0], np.where(v[:, 1] > neck, 1.0, np.where(v[:, 1] < 0.1, 0.55, 0.3)))
    was, v = v, f.rest(v, 2)
    for _ in range(4):  # where coming to rest folded a face over, its corners stay as they were
        way = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        before = np.cross(was[t[:, 1]] - was[t[:, 0]], was[t[:, 2]] - was[t[:, 0]])
        over = np.unique(t[(way * before).sum(1) < 0.3 * np.linalg.norm(way, axis=1) * np.linalg.norm(before, axis=1)])
        v[over] = was[over]

    def aside(p: Array, q: Array, out: Array) -> tuple[Array, Array]:
        d = p - q
        deep = d @ out
        d = d - deep[:, None] * out
        return d, np.where(np.abs(deep) < 0.045, np.linalg.norm(d, axis=1), 9.0)
    for q, out, r, _ in f.sockets:
        small = r < 0.0125
        for _ in range(4):
            e, _ = edges(t)
            mid, long = (v[e[:, 0]] + v[e[:, 1]]) / 2, np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
            x = aside(mid, q, out)[1] / r
            mark = (x < 2.1) & (long > r * ((1.25 if small else 0.8) + 0.7 * np.clip(x - 1.2, 0, 1)))
            if not mark.any():
                break
            v, t = divide(v, t, e[mark], f.rest(mid[mark], 1))
        for wide in (1.2,) if small else (0.9, 1.22):
            v, t = cut(v, t, lambda p, q=q, out=out, w=wide * r: aside(p, q, out)[1] - w, lambda p, q=q, out=out, r=r: aside(p, q, out)[1] - 3 * r, 0.12)
    n = f.out(v)
    way = n.copy()
    tint = np.repeat((0.5 * shade(v, n))[:, None], 3, 1)
    for q, out, r, high in f.sockets:
        d, x = aside(v, q, out)
        x, side = x / r, unit(d)
        ph = np.random.default_rng(int(abs(q @ (311, 577, 919)) * 100)).uniform(0, TURN, 2)
        a = np.arctan2(side @ unit(np.cross((0.2, 1.0, 0.1), out)), side[:, 1])
        much = high * (0.8 + 0.3 * np.sin(a + ph[0]) + 0.25 * np.sin(3 * a + ph[1]))
        up = np.interp(x, (0.9, 1.22, 1.5, 2.0), (-1.2, 1.0, 0.42, 0.0))
        v = v + way * (much * up)[:, None]
        slope = np.interp(x, (0.85, 0.95, 1.18, 1.3, 1.5, 1.8, 2.1), (3.0, 4.0, 1.0, -1.6, -1.6, -0.6, 0.0)) * (x < 2.1)
        n = unit(n - side * (slope * much / r)[:, None])
    t = t[np.sort(np.unique(np.sort(t, 1), axis=0, return_index=True)[1])]  # thinning can leave a face twice, back to back
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    t = t[np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1) > 1e-9]
    if hidden is not None:
        t = t[~(hidden(v) < 0)[t].all(1)]
    keep, t = np.unique(t, return_inverse=True)
    t = t.reshape(-1, 3)
    m.triangles_of(blender(v[keep]), t, ["snow"] * len(t), np.concatenate([tint[keep], np.zeros((len(keep), 1))], 1)[t], blender(n[keep]))
    return range(first, len(m.faces))


# --- Where things meet its skin
def reach(f: Field, from_: Array, ways: Array, far: float = 0.75) -> Array:
    """How far lines from inside run until they leave the snow."""
    d = unit(np.asarray(ways, float))
    o = np.broadcast_to(np.asarray(from_, float), d.shape)
    s = np.arange(0, far, 0.004)
    v = f.at((o[:, None] + s[None, :, None] * d[:, None]).reshape(-1, 3)).reshape(len(d), -1)
    i = np.maximum((v > 0).argmax(1), 1)
    k = np.arange(len(d))
    a, b = v[k, i - 1], v[k, i]
    return s[i - 1] + 0.004 * np.clip(-a / np.maximum(b - a, 1e-9), 0, 1)


def on_skin(f: Field, from_: Vec, way: Vec) -> tuple[Array, Array]:
    """Where a line from inside comes out, and which way the surface looks there."""
    d = unit(np.asarray(way, float))
    q = np.asarray(from_, float) + reach(f, np.asarray(from_, float), d[None])[0] * d
    return q, f.out(q[None], 3)[0]


def sheet(m: Fine, p: Array, mat: str, tint: Tint | Array | Callable[[int], Tint], loop: bool = True, flip: bool = False, normal: Array | None = None) -> None:
    """A surface through rows of points (rows, columns, 3), page axes, closed round its columns, with smooth normals of its own. Outside is where along the columns crossed with along the rows looks.
    tint: one, one for each point, or for each row of faces."""
    nv = len(p)
    du = np.roll(p, -1, 1) - np.roll(p, 1, 1) if loop else np.gradient(p, axis=1)
    n = np.cross(du, np.gradient(p, axis=0)) * (-1 if flip else 1)
    flat = np.linalg.norm(n, axis=-1) < 1e-10
    n = unit(n)
    for j in np.flatnonzero(flat.any(1)):  # where it is drawn together to a point
        near = n[j + 1 if j < nv // 2 else j - 1]
        n[j] = unit(near.mean(0)) if np.ptp(p[j], axis=0).max() < 1e-6 else np.where(flat[j][:, None], near, n[j])
    if normal is not None:
        n = normal
    colour = np.asarray(tint, float) if not callable(tint) else None
    each = colour is not None and colour.ndim == 3
    if loop:
        p, n = np.concatenate([p, p[:, :1]], 1), np.concatenate([n, n[:, :1]], 1)
        if each:
            colour = np.concatenate([colour, colour[:, :1]], 1)
    k = p.shape[1]
    across = np.linalg.norm(np.diff(p, axis=1), axis=-1).max(0)
    along = np.linalg.norm(np.diff(p, axis=0), axis=-1).max(1)
    uv = np.stack(np.meshgrid(np.r_[0, np.cumsum(across)], np.r_[0, np.cumsum(along)]), -1).reshape(-1, 2)
    v, faces, row = blender_(p.reshape(-1, 3)), [], []
    for j in range(nv - 1):
        for i in range(k - 1):
            q = [j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i]
            if np.allclose(v[q[0]], v[q[1]], atol=1e-7):
                q = q[1:]
            elif np.allclose(v[q[2]], v[q[3]], atol=1e-7):
                q = q[:3]
            faces.append(q[::-1] if flip else q)
            row.append(j)
    first = len(m.faces)
    m.add(v, faces, mat, colour.reshape(-1, colour.shape[-1]) if each else colour if colour is not None else (0.5, 0.5, 0.5, 0.0), uv, smooth=True)
    turned = blender_(n.reshape(-1, 3))
    for i, q in enumerate(faces):
        m.normals[first + i] = turned[q]
        if callable(tint):
            m.tints[first + i] = np.tile(np.asarray(tint(row[i]), float), (len(q), 1))


def swept(m: Fine, line: Array, r: Array, mat: str, tint: Tint | Array | Callable[[int], Tint], sides: int, end: bool = True) -> None:
    """A round thing along a line, page axes; r: its thickness at each point, or at each point and side. end: drawn together at its tip."""
    p, n = np.asarray(line, float), len(line)
    r = np.asarray(r, float)
    r = np.broadcast_to(r if r.ndim == 2 else np.broadcast_to(r, n)[:, None], (n, sides))
    d = unit(np.gradient(p, axis=0))
    u = unit(np.cross(d[0], (0, 1.0, 0) if abs(d[0][1]) < 0.9 else (1.0, 0, 0)))
    a = np.arange(sides) / sides * TURN
    rows = []
    for i in range(n):
        u = unit(u - d[i] * (u @ d[i]))
        w = np.cross(d[i], u)
        rows.append(p[i] + r[i][:, None] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    q = np.array(rows)
    if end:
        q = np.concatenate([q, np.broadcast_to(q[-1].mean(0) + d[-1] * r[-1].mean() * 0.35, (1, sides, 3))])
    sheet(m, q, mat, tint)


def rimmed(f: Snow, q: Array, r: float, high: float = 0.003) -> None:
    """Remembers that something this wide was pushed in here."""
    f.sockets.append((q, f.out(q[None], 3)[0], r, high))


def ico(times: int) -> tuple[Array, Array]:
    """A round thing of even triangles."""
    g = (1 + 5**0.5) / 2
    v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [unit(np.array(p, float)) for p in v]
    for _ in range(times):
        mid: dict[tuple[int, int], int] = {}

        def half(a: int, b: int, mid: dict[tuple[int, int], int] = mid) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(v)
                v.append(unit(v[a] + v[b]))
            return mid[key]
        f = [t for a, b, c in f for ab, bc, ca in [(half(a, b), half(b, c), half(c, a))] for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))]
    return np.array(v), np.array(f)


def coal(m: Fine, f: Snow, from_: Vec, way: Vec, r: float, rng: np.random.Generator, far: bool, color: str = COAL, deep: float = 0.3) -> None:
    """A lump broken off a larger one, its edges rubbed round in the scuttle, pressed into the snow by a thumb."""
    q, out = on_skin(f, from_, way)
    if far:
        v, t = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1.0)]), np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4)])
        w = np.stack([unit(np.cross((0, 1, 0), out)), np.cross(out, unit(np.cross((0, 1, 0), out))), out], -1)
        m.add(blender_(q + v @ w.T * r), t, "plastic", plain(color))
        return
    v, t = ico(2 if r > 0.012 else 1)
    planes, off = unit(rng.normal(size=(9, 3))), rng.uniform(0.66, 0.92, 9)
    # Cut flat by its breaks, but softly: no edge is sharper than a finger feels.
    cuts = np.concatenate([np.ones((len(v), 1)), np.where(v @ planes.T > 0.05, off / np.maximum(v @ planes.T, 0.05), 9)], 1)
    size = -np.log(np.exp(-cuts * 14).sum(1)) / 14
    p = v * size[:, None] * rng.uniform(0.86, 1.14, 3)
    turn = clay.rotation(*rng.uniform(0, 360, 3))
    p = p @ turn.T
    n = np.zeros_like(p)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], face)
    n = unit(n)
    t = t[(p[t] @ out).max(1) > -0.28]
    m.triangles_of(blender_(p * r + q - out * r * deep), t, ["rubber"] * len(t), np.broadcast_to(plain(color, "rubber"), (len(t), 3, 4)), blender_(n))
    rimmed(f, q, r * 0.95, 0.0034 if r > 0.012 else 0.002)


def disc(m: Fine, f: Snow, from_: Vec, way: Vec, profile: Sequence[tuple[float, float]], mat: str, tint: Tint | Callable[[int], Tint], n: int = 24, turn: float = 0.0, edge: Callable[[Array], Array] | None = None) -> None:
    """Something flat and round pushed in: profile from its rim to its middle, (how far out, how far from the snow). edge: how much further out than that, by angle."""
    q, out = on_skin(f, from_, way)
    side = unit(np.cross((0, 1.0, 0), out))
    up = np.cross(out, side)
    a = np.arange(n) / n * TURN + turn
    more = edge(a) if edge else np.zeros(n)
    big = max(x for x, _ in profile)
    sheet(m, np.array([q + ((x + more * (x / big) ** 4)[:, None]) * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * up) + h * out for x, h in profile]), mat, tint)
    rimmed(f, q, big, 0.003)


def carrot(m: Fine, f: Snow, from_: Vec, way: Vec, long: float, r: float, far: bool, droop: float = 0.0, bitten: bool = False, seed: int = 0) -> None:
    """Thick where it was cut off, ringed and scarred, a little crooked, thin as a string at its tip."""
    q, _ = on_skin(f, from_, way)
    d = unit(np.asarray(way, float))
    if far:
        t = np.linspace(0, 1, 3)
        p = q + t[:, None] * long * d - np.c_[t * 0, droop * t**2, t * 0]
        swept(m, p, r * (1 - 0.8 * t), "plastic", plain(CARROT), 5, False)
        return
    rng = np.random.default_rng(seed)
    n, sides = (16, 14) if r > 0.015 else (11, 10)
    t = np.linspace(0, 1, n)
    p = q + (t[:, None] * (long + 0.02) - 0.02) * d
    p[:, 1] -= droop * t**2
    p[:, 0] += 0.05 * long * np.sin(t * 3.3 + seed)
    thick = r * (1 - 0.35 * t - 0.12 * t**3 if bitten else 1.02 - 0.55 * t - 0.4 * t**5)
    ring = 1 - np.where(np.arange(n) % 2, rng.uniform(0.02, 0.06, n), 0)
    rr = thick[:, None] * ring[:, None] * (1 + 0.035 * np.sin(np.arange(sides) / sides * TURN * 2 + 1) + rng.normal(0, 0.012, (n, sides)))
    skin, deep = np.array(plain(CARROT, "cloth_plain")), np.array(plain("#a8470f", "cloth_plain"))
    # Its rings are lines of earth that no washing takes away.
    tint = np.broadcast_to(np.where((np.arange(n) % 2 == 1)[:, None], 0.6 * skin + 0.4 * deep, skin)[:, None], (n, sides, 4))
    swept(m, p, rr, "plastic", np.concatenate([tint, np.broadcast_to(np.array(plain("#d9822f" if bitten else "#b9581c", "cloth_plain")), (1, sides, 4))]), sides)
    rimmed(f, q, r * 1.03, 0.0042)


def branch(m: Fine, points: Sequence[Vec], r: float, far: bool, twigs: Sequence[Sequence[Vec]] = (), seed: int = 0, f: Snow | None = None, snow: bool = True) -> None:
    """An arm: a branch off the maple as it broke, thicker at every knot, kinked where a twig leaves it; snow along whatever lies flat enough. Page axes."""
    rng = np.random.default_rng(seed)
    for k, given in enumerate([points, *twigs]):
        if far:
            p = np.asarray(given, float)
            if k < 3:
                swept(m, p, r * (1.0 if k == 0 else 0.7) * np.linspace(1, 0.5, len(p)), "bark_maple", STICK, 3, False)
            continue
        n, sides = (len(given) - 1) * (4 if k == 0 else 3) + 1, 12 if k == 0 else 7
        p = clay.smooth(given, n)
        # Straight between its knots, turned a little at each.
        p[1:-1] += rng.normal(0, 0.0022, p[1:-1].shape)
        thick = r * (1.0 if k == 0 else 0.48) * np.linspace(1.08, 0.5 if k == 0 else 0.42, n)
        thick[1:-1] *= np.where(rng.random(n - 2) < 0.3, rng.uniform(1.12, 1.3, n - 2), rng.uniform(0.94, 1.03, n - 2))
        rr = thick[:, None] * (1 + rng.normal(0, 0.05, (n, sides)))
        tint = np.broadcast_to(np.array(STICK), (n + 1, sides, 4)).copy()
        tint *= np.r_[rng.uniform(0.8, 1.2, n), 1][:, None, None]
        tint[-1] = plain("#b08a5e", "bark_maple")  # where it snapped
        tint[-1, :, 3] = 0
        swept(m, p, rr, "bark_maple", np.clip(tint, 0, 1), sides)
        if snow:
            level = np.abs(unit(np.gradient(p, axis=0))[:, 1]) < 0.62
            j = 1 if k else n // 5
            while j < n - 1:
                e = j
                while e < n - 1 and level[e] and e - j < 6:
                    e += 1
                if e - j >= 2:
                    s = p[j:e] + np.c_[np.zeros(e - j), thick[j:e] * 0.72, np.zeros(e - j)]
                    ridge(m, blender_(s), thick[j:e] * 2.05, r * 0.95, seed=seed + j)
                j = e + 1 + int(rng.random() < 0.4)
    if f is not None and not far:
        a, b = np.asarray(points[0], float), np.asarray(points[1], float)
        s = a + np.linspace(0, 1, 60)[:, None] * (b - a)
        rimmed(f, f.rest(s[(f.at(s) > 0).argmax()][None], 2)[0], r * 1.15, 0.005)


def litter(m: Fine, f: Field, middle: Vec, low: float, high: float, n: int, seed: int, lap: Field | None = None) -> None:
    """What the lawn gave up with its snow, most of it along the edge of a lap: blades of grass, bent and pressed on, a few brown maple leaves."""
    rng = np.random.default_rng(seed)
    t, y = rng.uniform(0, TURN, n * 14), rng.uniform(low, high, n * 14)
    o = np.stack([np.full(len(t), middle[0]), y, np.full(len(t), middle[2])], -1)
    d = np.stack([np.sin(t), np.zeros(len(t)), np.cos(t)], -1)
    at = o + reach(f, o, d)[:, None] * d
    if lap is not None:
        order = np.argsort(lap.at(at) + 0.12 * rng.random(len(at)) + 9 * (rng.random(len(at)) < 0.5))
        at = at[np.r_[order[: n * 3 // 4], order[-(n - n * 3 // 4) :]]]
    for k, q in enumerate(at[:n]):
        out = f.out(q[None], 3)[0]
        side = unit(np.cross(out, rng.normal(size=3)))
        way = np.cross(side, out)
        if k % 8 == 3:
            size = rng.uniform(0.022, 0.036)
            x, z, up = leaf_lines(rng)
            p = q + size * (x[:, None] * side + z[:, None] * way) + (0.002 + size * 0.45 * up)[:, None] * out
            v = np.vstack([p, q + out * 0.003])
            brown = np.array([0.34, 0.17, 0.07]) * rng.uniform(0.7, 1.2)
            right = np.dot(np.cross(p[0] - v[12], p[1] - v[12]), out) > 0
            m.add(blender_(v), [(i, (i + 1) % 12, 12) if right else ((i + 1) % 12, i, 12) for i in range(12)], "cloth_plain", (*brown, 0.4), smooth=True)
            continue
        long, wide = rng.uniform(0.03, 0.085), rng.uniform(0.0011, 0.002)
        s = np.linspace(-0.5, 0.5, 4)
        line = f.rest(q + (s * long)[:, None] * way + (rng.uniform(-0.5, 0.5) * s * s * long)[:, None] * side, 2) + out * 0.0016
        line[-1] += out * rng.uniform(0, 0.012)
        v = np.vstack([line - side * wide, line + side * wide])
        straw = np.array([0.36, 0.30, 0.13]) * rng.uniform(0.6, 1.25) if rng.random() < 0.7 else np.array([0.16, 0.24, 0.08])
        quad = [(i, i + 1, i + 5, i + 4) for i in range(3)]
        if np.dot(np.cross(v[1] - v[0], v[4] - v[0]), out) < 0:
            quad = [g[::-1] for g in quad]
        m.add(blender_(v), quad, "cloth_plain", (*straw, 0.3), smooth=True)


# --- Wool and felt
def around(n: int, start: float = np.pi) -> Array:
    """Angles from the front toward +x; the first one, where a sheet closes, at the back."""
    return np.arange(n) / n * TURN + start


def ring(where: Place, a: Array, r: Array, y: Array | float, wide: tuple[float, float] = (1, 1)) -> Array:
    return where.out(np.stack([np.sin(a) * r * wide[0], np.broadcast_to(y, a.shape), np.cos(a) * r * wide[1]], -1))


def girth(f: Field, where: Place, a: Array, y: Array | float) -> Array:
    """How far out the snow reaches at height y of that place, all round."""
    y = np.broadcast_to(y, a.shape)
    return reach(f, where.out(np.stack([0 * a, y, 0 * a], -1)), np.stack([np.sin(a), 0 * a, np.cos(a)], -1) @ where.turn.T)


def even(r: Array, times: int = 3) -> Array:
    """Cloth does not follow every dent."""
    for _ in range(times):
        r = 0.5 * r + 0.25 * np.roll(r, 1) + 0.25 * np.roll(r, -1)
    return r


def neck_ring(f: Field, where: Place, n: int, y: float, half: float) -> tuple[Array, Array]:
    a = around(n)
    return a, even(np.min([girth(f, where, a, y + d) for d in (-half * 0.6, 0, half * 0.6)], 0), 4)


def wound(m: Fine, f: Field, where: Place, y: float, tint: Tint, far: bool, wide: float = 0.095, thick: float = 0.03, tilt: Callable[[Array], Array] | None = None, seed: int = 0, out: float = 0.0, n: int = 40, rows: int = 13) -> None:
    """Once round the neck: a wide knitted band drawn together into three or four long folds, thicker here, slack there, its upper edge fallen over. where: the neck, y up along it."""
    rng = np.random.default_rng(seed)
    n = 9 if far else n
    a, r = neck_ring(f, where, n, y, wide / 2)
    # Where the neck runs into a shoulder the snow ends far out, and the band would jump there and tear: it goes into the shoulder instead.
    if (r > (most := 1.16 * float(np.median(r)))).any():
        r = even(np.minimum(r, most), 3)
    r = r + out
    ph = rng.uniform(0, TURN, 6)
    slack = 0.5 + 0.3 * np.sin(a + ph[0]) + 0.2 * np.sin(3 * a + ph[1])
    lift = (tilt(a) if tilt else 0) + 0.006 * np.sin(2 * a + ph[2]) + 0.004 * np.sin(5 * a + ph[3])
    c = np.linspace(-1.95, 2.15, 4 if far else rows)
    grid = []
    for e in c:
        fold = 0 if far else 0.0052 * np.cos(e * 4.4 * min(1, rows / 14) + ph[4] + 0.9 * np.sin(a + ph[5]) + 0.5 * np.sin(2 * a + ph[1])) * np.clip(2.2 - abs(e), 0, 1)
        away = thick * (0.25 + np.cos(e) * (0.85 + 0.35 * slack)) + fold
        high = wide * 0.5 * np.sin(np.clip(e, -1.57, 1.57)) * (0.88 + 0.22 * slack) - np.clip(abs(e) - 1.57, 0, 1) * 0.012 * np.sign(e) + lift
        grid.append(ring(where, a, r + away, y + high))
    sheet(m, np.array(grid), "wool", tint)


def tail(m: Fine, f: Field, where: Place, y: float, t: float, long: float, tint: Callable[[float], Tint], far: bool, wide: float = 0.1, over: float = 0.045, drift: float = 0.0, seed: int = 0, thick: float = 0.011, fringe: float = 0.055, rows: int = 20,
         turn: float = 0.0) -> None:
    """The end that hangs down in front: over the band round the neck, drawn together there, then flat on the chest and straight down from where the chest is widest. t: where, as an angle from the front.
    over: how far out the band stands. tint: by how far down, 0 to 1. turn: how far it has twisted by its end, radians."""
    rng = np.random.default_rng(seed)
    nv, nu = (4, 2) if far else (rows, 11)
    s = np.linspace(0, 1, nv + 1) if far else np.r_[0, 0.02, 0.042, 0.066, 0.1 + 0.9 * np.linspace(0, 1, nv - 3) ** 1.1]
    u = np.linspace(-1, 1, nu)
    grown = np.clip(0.62 + 1.6 * s, 0, 1)
    ph = rng.uniform(0, TURN, 4)
    o = where.at + where.turn[:, 1] * y
    side, out = np.array([np.cos(t), 0, -np.sin(t)]), np.array([np.sin(t), 0, np.cos(t)])
    along = u[None] * wide / 2 * grown[:, None] + (drift * s**1.4 * long)[:, None] + 0.006 * np.sin(s * 5 + ph[0])[:, None]
    bow = np.clip(s / 0.08, 0, 1) * np.pi / 2  # over the band in a quarter round
    down = np.where(s < 0.08, 0.03 * np.cos(bow), -(s - 0.08) / 0.92 * long)
    # Out to the skin, straight ahead of each thread.
    base = o + along[..., None] * side
    base = np.stack([base[..., 0], np.broadcast_to((o[1] + down)[:, None], along.shape), base[..., 2]], -1)
    back = base.reshape(-1, 3) - out * 0.0
    skin = reach(f, back, np.broadcast_to(out, back.shape)).reshape(along.shape)
    for _ in range(0 if far else 3):  # a woven thing does not go into every dent
        skin[:, 1:-1] = np.maximum(skin[:, 1:-1], 0.5 * (skin[:, 2:] + skin[:, :-2]))
        skin[1:-1] = np.maximum(skin[1:-1], 0.5 * (skin[2:] + skin[:-2]))
    neck = skin[: max(2, nv // 6)].min()
    away = np.maximum(skin + 0.006, neck + over * (0.35 + 0.65 * np.sin(bow))[:, None])
    away = np.maximum.accumulate(away, 0)
    for _ in range(0 if far else 4):
        away[1:-1] = np.maximum(0.5 * away[1:-1] + 0.25 * away[:-2] + 0.25 * away[2:], skin[1:-1] + 0.004)
    if not far:
        # Folds that begin where it is drawn together and run out toward its end.
        deep = 0.0095 * np.exp(-s * 2.2) + 0.0035
        away = away + deep[:, None] * (1 + np.sin(u[None] * 4.6 + ph[1] + 1.3 * s[:, None])) + 0.004 * (1 + np.sin(s * 9 + ph[2])[:, None])
        away = away + (np.sin(turn) * s**2)[:, None] * (u[None] + 1) * wide / 2
    front = base + (away + thick)[..., None] * out
    rear = base + away[..., None] * out
    hue = lambda j: tint(float(s[min(j, nv - 1)] + s[min(j, nv - 1) + 1]) / 2)
    if far:
        sheet(m, front[::-1], "wool", lambda j: hue(nv - 1 - j), loop=False)
        return
    # One closed loop of points for each row: its face, a round edge, its back in fewer, the other edge.
    mid = (front + rear) / 2
    edge = side * thick * 0.42
    loop_ = np.concatenate([front, (mid[:, -1:] + edge), rear[:, ::-5], (mid[:, :1] - edge)], 1)
    last = np.broadcast_to(mid[-1:, :].mean(1, keepdims=True), (1, loop_.shape[1], 3)).copy()
    last[0, :nu] = mid[-1] - np.array([0, 0.002, 0])
    last[0, nu:] = np.concatenate([mid[-1:, -1:], mid[-1:, ::-5], mid[-1:, :1]], 1)[0] - np.array([0, 0.002, 0])
    q = np.concatenate([loop_, last])[::-1]
    sheet(m, q, "wool", lambda j: hue(max(0, nv - j)) if j else hue(nv - 1))
    # Fringe: two threads drawn through at each knot.
    for k in range(8):
        w = (k + 0.5) / 8 * (nu - 1)
        i = min(int(w), nu - 2)
        p = mid[-1, i] * (1 - w + i) + mid[-1, i + 1] * (w - i)
        for _ in range(2):
            lean = np.array([rng.normal(0, 0.006), 0, rng.normal(0, 0.006)])
            swept(m, np.array([p + (0, 0.004, 0), p + lean * 0.5 - (0, fringe * 0.4, 0), p + lean + side * drift * 0.02 - (0, fringe * rng.uniform(0.86, 1.1), 0)]), np.array([0.0034, 0.0032, 0.0026]), "wool", tint(1.0), 3, False)


def bobble(m: Fine, at: Array, r: float, tint: Tint, far: bool, seed: int = 0, many: int = 125) -> None:
    """Wound round two rings of cardboard and cut open: ends of yarn on all sides, no two the same length, dark between them, flatter where it lies."""
    rng = np.random.default_rng(seed)
    v, t = ico(0 if far else 1)
    core = r * (0.95 if far else 0.74)
    c = np.array(tint, float)
    m.triangles_of(blender_(at + v * core), t, ["wool"] * len(t), np.broadcast_to(c * ((1, 1, 1, 1) if far else (0.55, 0.55, 0.55, 1)), (len(t), 3, 4)), blender_(v))
    if far:
        return
    i = np.arange(many) + 0.5
    lat, lon = np.arccos(1 - 2 * i / many), np.pi * (1 + 5**0.5) * i
    way = np.stack([np.cos(lon) * np.sin(lat), np.cos(lat), np.sin(lon) * np.sin(lat)], -1)
    for d in way:
        d = unit(d + rng.normal(0, 0.13, 3))
        bend = unit(d + rng.normal(0, 0.3, 3) - (0, 0.18, 0))
        long = r * rng.uniform(0.9, 1.1)
        a, b = at + d * core * 0.8, at + d * long * 0.72 + bend * long * 0.28
        w = r * rng.uniform(0.085, 0.115)
        u = unit(np.cross(d, (0.3, 1.0, 0.2)))
        n = np.cross(d, u)
        tri = [np.cos(q) * u + np.sin(q) * n for q in (0.0, TURN / 3, 2 * TURN / 3)]
        p = np.array([a + e * w * 0.7 for e in tri] + [b + e * w for e in tri])
        shade = c * (*[rng.uniform(0.86, 1.08)] * 3, 1)
        tints = np.array([shade * (0.6, 0.6, 0.6, 1)] * 3 + [shade] * 3)
        faces = np.array([(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5), (3, 4, 5)])
        nn = np.array([unit(e + d * 0.6) for e in tri] + [unit(e * 0.8 + d) for e in tri])
        m.triangles_of(blender_(p), faces, ["wool"] * 7, np.clip(tints, 0, 1)[faces], blender_(nn))


def knitted_cap(m: Fine, f: Field, on: Place, spine: Sequence[Vec], tint: Tint, cuff: Tint, far: bool, low: Callable[[Array], Array], high: float = 0.066, ribs: int = 25, seed: int = 0) -> None:
    """Pulled over a head it was not made for: the turn-up ribbed and stretched wide, the rest a sack that stands up a little, tips over to one side and folds where it bends.
    on: the head's middle and tilt. low(angle): how high its edge sits there. spine: the sack's middle line in the head's frame, radius fourth."""
    rng = np.random.default_rng(seed)
    n = 10 if far else ribs * 4
    a = around(n)
    base = low(a)
    r = even(np.maximum(girth(f, on, a, base + 0.01), girth(f, on, a, base + high * 0.6)), 3 if far else 9)
    knit = np.zeros(n) if far else np.tile((1.0, 1.0, -1.0, -1.0), ribs) * 0.0019
    slack = 1 + 0.12 * np.sin(2 * a + rng.uniform(0, 6)) + 0.08 * np.sin(5 * a + rng.uniform(0, 6))
    prof = [(0.002, 0.004, 0.0), (0.0075, -0.0005, 0.4), (0.0145, 0.0005, 0.8), (0.021, 0.0075, 1), (0.0245, 0.024, 1), (0.0228, 0.045, 1), (0.0155, 0.061, 0.7), (0.002, 0.066, 0)] if not far else [(0.0, 0.0, 0), (0.022, 0.03, 0), (0.0, 0.066, 0)]
    sheet(m, np.array([ring(on, a, r + o * slack + knit * w, base + h / 0.066 * high * (1 + 0.05 * np.sin(3 * a + 1))) for o, h, w in prof]), "wool", cuff)
    # The sack. Its first ring stands in the turn-up, the others are at right angles to its middle line.
    k, rows = (9, 4) if far else (38, 23)
    a = around(k)
    q = clay.smooth(spine, rows)
    p, rad = q[:, :3], q[:, 3]
    d = unit(np.gradient(p, axis=0))
    d[0] = (0, 1, 0)
    bend = np.gradient(d, axis=0)
    ph = rng.uniform(0, TURN, 5)
    grid = []
    foot = np.interp(a % TURN, np.sort(around(n) % TURN), r[np.argsort(around(n) % TURN)], period=TURN) - 0.002
    rim_ = np.interp(a % TURN, np.sort(around(n) % TURN), base[np.argsort(around(n) % TURN)], period=TURN) + high * 0.8
    for j in range(rows):
        s = j / (rows - 1)
        z = unit(np.array([0, 0, 1.0]) - d[j] * d[j][2])
        x = np.cross(d[j], z)
        way = np.sin(a)[:, None] * x + np.cos(a)[:, None] * z
        inner = np.clip((way @ unit(bend[j])) if np.linalg.norm(bend[j]) > 1e-4 else 0 * a, 0, 1)
        wave = 0 * a if far else (0.13 * inner * np.sin(s * 23 + 1.2 * np.sin(2 * a + ph[0])) * np.clip(4 * s, 0, 1) * np.clip(4 * (1 - s), 0, 1)
                              + (0.012 + 0.05 * s**2) * np.sin(9 * a + ph[1] + 2 * s) * np.clip(5 * (1 - s), 0, 1) + 0.035 * np.sin(3 * a + ph[2] + 5 * s) + 0.035 * np.sin(s * 15 + 1.5 * np.sin(a + ph[3])) * np.clip(5 * s, 0, 1) * np.clip(3 * (1 - s), 0, 1))
        out = p[j] + (rad[j] * (1 + wave))[:, None] * way
        w = np.clip(s * 4.5, 0, 1)
        w = w * w * (3 - 2 * w)
        start = np.stack([np.sin(a) * foot, rim_ + s * 0.12, np.cos(a) * foot], -1)
        grid.append(on.out(start * (1 - w) + out * w))
    g = np.array(grid)
    if not far:  # it lies on the head, never in it, nor in its own turn-up
        inside = np.maximum(0.007 - f.at(g.reshape(-1, 3)), 0)
        g = (g.reshape(-1, 3) + f.out(g.reshape(-1, 3), 2) * inside[:, None]).reshape(g.shape)
    sheet(m, g, "wool", tint)


def brim(m: Fine, on: Place, crown: tuple[float, float], wide: tuple[float, float], lift: Callable[[Array], Array], tint: Tint, far: bool, thick: float = 0.0045, n: int = 46) -> None:
    """Felt that runs out from the crown's foot (half sizes along x and z), and back over a round edge. lift: how far that edge has come up, by angle."""
    a = around(12 if far else n)
    prof = [(-0.1, -1), (0.55, -1), (0.9, -1), (1.0, -0.55), (1.012, 0.1), (0.985, 0.8), (0.8, 1), (0.45, 1), (0.0, 1.5)] if not far else [(0.0, -1), (1.0, 0), (0.0, 1)]
    up = lift(a)
    grid = []
    for t, h in prof:
        x, z = (np.sin(a) * (crown[0] + (wide[0] - crown[0]) * t), np.cos(a) * (crown[1] + (wide[1] - crown[1]) * t))
        grid.append(on.out(np.stack([x, up * max(t, 0) ** 2 + h * thick / 2, z], -1)))
    sheet(m, np.array(grid), "cloth_plain", tint)


def crown(m: Fine, on: Place, half: tuple[float, float], rows: Sequence[tuple[float, float]], dent: Callable[[Array, Array], Array], tint: Tint, far: bool, n: int = 40, mat: str = "cloth_plain", sink: Callable[[Array, Array], Array] | None = None) -> None:
    """What stands on the brim: rows of (width against its foot, height); dent(points in its own frame, angles): how far each has been pushed in, metres. sink(x, z): how far its lid has gone down there."""
    a = around(12 if far else n)
    grid = []
    for k, h in rows:
        p = np.stack([np.sin(a) * half[0] * k, np.full(len(a), h), np.cos(a) * half[1] * k], -1)
        if not far:
            p = p - (dent(p, a) * min(1, 2 * k))[:, None] * np.stack([np.sin(a), 0 * a, np.cos(a)], -1)
        if sink is not None:
            p[:, 1] -= sink(p[:, 0], p[:, 2]) * np.clip((h / rows[-1][1] - 0.6) / 0.4, 0, 1)
        grid.append(on.out(p))
    sheet(m, np.array(grid), mat, tint)


def tops(m: Fine, lo: tuple[float, float], hi: tuple[float, float], floor: float, bare: Sequence[range], h: float = 0.007, close: tuple[int, float] = (0, 0.0)) -> Field:
    """Everything built so far as the snow that falls sees it: the highest thing over each spot, solid down to the floor. lo, hi: along x and z, page axes. bare: faces that hold none.
    close: how many times small dents are evened out above that height, as snow fills them."""
    v, faces = shapes(m, range(len(m.faces)))
    tree = BVHTree.FromPolygons([Vector(p) for p in v], faces)
    x, z = np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h)
    high = np.full((len(x), len(z)), floor - 0.05)
    for i, a in enumerate(x):
        for k, b in enumerate(z):
            at, _, face, _ = tree.ray_cast(Vector((a, -b, 3.0)), Vector((0, 0, -1)))
            if at is not None and not any(face in some for some in bare):
                high[i, k] = max(at.z, floor - 0.05)
    for _ in range(close[0]):
        near = soft(high, 2)
        high = np.where((high > close[1]) & (np.abs(near - high) < 0.03), np.maximum(high, near), high)
    y = np.arange(floor, high.max() + 6 * h, h)
    return Field(np.clip(y[None, :, None] - high[:, None], -0.2, 0.2), np.array([x[0], y[0], z[0]]), h)


def fallen(m: Fine, snow: Field, triangles: int, far: bool) -> None:
    lay(m, snow, triangles, "snow", far=far)


def seat(f: Field, head: Place, r: float) -> float:
    """How high on the head something open below, that wide, comes to sit."""
    a = around(24)
    y = np.linspace(0, 0.24, 49)
    g = [girth(f, head, a, e).mean() for e in y]
    return float(y[int(np.argmax(np.array(g) < r))])


def snowman_a() -> Asset:
    """A father's work with a boy on his shoulders: he rolled it over the whole lawn until it was round, set one ball on the other and filled the joints with his bare hands; the boy pressed in the coal as far up as he was
    lifted, a row of buttons and a mouth from ear to ear, and gave it the top hat out of the dressing-up box, which is too small for it. It stands a little off plumb and looks down at whoever is as tall as he is."""
    a = Asset("snowman_a")
    c = Sculpt((-0.6, -0.1, -0.6), (0.6, 1.56, 0.6), 0.0095)
    balls = (((0, 0.335, 0), (0.405, 0.375, 0.395)), ((0.022, 0.865, 0.008), (0.288, 0.262, 0.278)), ((0.0, 1.258, 0.03), (0.181, 0.172, 0.177)))
    trodden(c, (0.39, 0.38), 100)
    turns = (None, clay.rotation(roll=-4), clay.rotation(roll=3, pitch=-3))
    for (at, r), t, k in zip(balls, turns, (0.06, 0.03, 0.02)):
        ball(c, at, r, t, k)
    laps = [rolled(c, *balls[0], 101, 0.03), rolled(c, *balls[1], 102, 0.026), rolled(c, *balls[2], 103, 0.014, 2.6)]
    patted(c, 0.662, (0.262, 0.255), (0.012, 0.005), 13, 104)
    patted(c, 1.105, (0.135, 0.13), (0.01, 0.02), 9, 105)
    for t, y, turn, side in ((0.95, 0.9, 0.3, 1), (-0.85, 0.84, -0.25, -1), (2.4, 0.88, 0.1, 1), (-2.2, 0.4, 0.5, 1), (0.75, 0.42, 0.2, -1)):
        pressed(c, (0.01, y, 0), (np.sin(t), 0.05, np.cos(t)), 1.0, turn, side)
    f = packed(c, 11, 0.0095)
    head = place(balls[2][0], yaw=4, pitch=-4, roll=3)
    hat = head.up(seat(f, head, 0.1) - 0.012, clay.rotation(roll=-9, pitch=5, yaw=12))
    neck = place((0.01, 1.1, 0.018), roll=-3)
    caps: list[Field] = []

    def covered(p: Array) -> Array:
        q = (p - hat.at) @ hat.turn
        return np.maximum(np.hypot(q[:, 0], q[:, 2]) - 0.088, 0.012 - q[:, 1])

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(1)
        if not far:
            litter(m, f, (0, 0, 0), 0.1, 0.6, 26, 106, laps[0])
            litter(m, f, (0.022, 0, 0.008), 0.7, 1.02, 13, 107, laps[1])
        look = lambda x, y: head.way((x, y, 1))
        for s in (-1, 1):
            coal(m, f, head.at, look(s * 0.40, 0.27 + 0.02 * s), 0.017, rng, far)
        smile = np.linspace(-0.66, 0.66, 3 if far else 8)
        for i, t in enumerate(smile):
            coal(m, f, head.at, look(t, -0.26 - 0.3 * (1 - (t / 0.66) ** 2) + 0.025 * (-1) ** i), 0.0105, rng, far)
        first = len(m.faces)
        carrot(m, f, head.at, look(0.03, 0.0), 0.165, 0.0205, far, 0.014, seed=2)
        nose = range(first, len(m.faces))
        for h, x in ((1.0, 0.03), (0.875, 0.0), (0.745, 0.02)):
            coal(m, f, (0.022, h, 0), (x, 0, 1), 0.0175, rng, far)
        red, cream = plain("#8a1f22", "wool"), plain("#d9c9a0", "wool")
        wound(m, f, neck, -0.006, red, far, 0.088, 0.024, seed=2)
        if not far:
            wound(m, f, neck, 0.012, tuple(np.array(red) * (0.93, 0.93, 0.93, 1)), far, 0.07, 0.021, lambda t: -0.022 * np.cos(t - 0.4), 3, 0.017, 40, 10)
        striped = lambda s: cream if 0.64 < s < 0.72 or 0.77 < s < 0.81 or 0.86 < s < 0.9 else red
        tail(m, f, neck, 0.0, 0.42, 0.45, striped, far, 0.105, 0.058, -0.05, 4)
        if not far:
            tail(m, f, neck, -0.012, 0.8, 0.29, striped, far, 0.1, 0.05, 0.16, 5, turn=0.35)
        branch(m, [(-0.2, 0.93, 0.0), (-0.38, 0.985, 0.03), (-0.55, 0.99, 0.075), (-0.64, 1.07, 0.09), (-0.76, 1.12, 0.1)], 0.0135, far,
               [[(-0.55, 0.99, 0.075), (-0.66, 0.965, 0.13), (-0.77, 0.99, 0.17)], [(-0.64, 1.07, 0.09), (-0.655, 1.15, 0.085), (-0.7, 1.21, 0.06)], [(-0.38, 0.985, 0.03), (-0.42, 1.04, 0.05), (-0.43, 1.07, 0.055)]], 3, f)
        branch(m, [(0.22, 0.92, 0.0), (0.42, 0.9, 0.045), (0.57, 0.845, 0.08), (0.68, 0.87, 0.1), (0.78, 0.85, 0.13)], 0.0125, far,
               [[(0.57, 0.845, 0.08), (0.68, 0.79, 0.12), (0.76, 0.795, 0.14)], [(0.68, 0.87, 0.1), (0.73, 0.94, 0.09), (0.78, 0.97, 0.1)]], 4, f)
        # Felt, taller once: somebody has sat on it, and put it right with a fist from inside.
        felt, silk = plain("#211e21", "cloth_plain"), plain("#7a1a1e", "cloth_plain")
        brim(m, hat, (0.1, 0.108), (0.158, 0.17), lambda t: 0.021 * np.sin(t) ** 2 - 0.006 + 0.004 * np.sin(3 * t + 1), felt, far)
        dent = lambda p, t: 0.017 * np.exp(-(((p[:, 1] - 0.1) / 0.035) ** 2) - (np.angle(np.exp(1j * (t - 0.75))) / 0.5) ** 2) + 0.004 * np.sin(2 * t + p[:, 1] * 30) * np.clip(p[:, 1] * 12, 0, 1)
        side = [(1.0, 0.0), (0.965, 0.012), (0.95, 0.04), (0.945, 0.07), (0.95, 0.1), (0.97, 0.13), (0.995, 0.152), (1.0, 0.1575), (0.985, 0.162), (0.95, 0.1625), (0.6, 0.158), (0.0, 0.156)] if not far else [(1, 0), (0.95, 0.07), (1.0, 0.16), (0, 0.158)]
        crown(m, hat, (0.1, 0.108), side, dent, felt, far, sink=lambda x, z: 0.012 * np.clip(0.6 + 6 * x - 5 * z, 0, 1.6))
        own = body(m, f, far, (3350, 250), 1.1, covered, laps)
        if not far:
            crown(m, hat, (0.1018, 0.1098), [(0.96, 0.006), (0.98, 0.009), (0.966, 0.038), (0.948, 0.041)], dent, silk, far)
            caps.append(settled(tops(m, (-0.27, -0.24), (0.27, 0.29), 1.03, [nose, own], close=(3, hat.at[1] + 0.09)), 0.032, round_=0.03, lip=0.004, steep=1.0, seed=21, least=0.02, sink=0.003, bumps=0.16, size=0.09, ragged=0.012,
                                keep=lambda x, z, y: np.where(y > 1.36, 1.0, 0.45) * np.clip(1.12 - 0.5 * (np.sin(3 * x * 9 + 1) * np.sin(z * 21)), 0.4, 1.2)))
        fallen(m, caps[0], 70 if far else 850, far)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.42, 1.6)
    return a


def snowman_b() -> Asset:
    """The two middle ones', seven and nine, made in twenty minutes and quarrelled over: too much snow at the bottom, so that the rest had to be thrown on, leaning back and laughing with his whole face, a mouth scooped out with a
    mitten. One eye is hers, one is his. Buttons are thumbprint cookies from the first tray, which had burnt; somebody has bitten the end off his nose. The cap was knitted by an aunt for a grown man's head."""
    a = Asset("snowman_b")
    c = Sculpt((-0.64, -0.1, -0.62), (0.64, 1.46, 0.62), 0.0095)
    balls = (((0, 0.295, 0), (0.452, 0.335, 0.432)), ((-0.035, 0.76, -0.025), (0.318, 0.245, 0.302)), ((-0.088, 1.125, -0.052), (0.192, 0.17, 0.184)))
    trodden(c, (0.43, 0.41), 110)
    turns = (clay.rotation(roll=-3), clay.rotation(roll=9, pitch=5), clay.rotation(pitch=9, roll=11))
    for (at, r), t, k in zip(balls, turns, (0.06, 0.03, 0.02)):
        ball(c, at, r, t, k)
    laps = [rolled(c, *balls[0], 111, 0.036, 2.7), rolled(c, *balls[1], 112, 0.024, 3.0), rolled(c, *balls[2], 113, 0.017, 2.4)]
    # Handfuls thrown on afterwards.
    rng_ = np.random.default_rng(118)
    for t, y, s in ((0.5, 0.56, 1.2), (1.5, 0.53, 1.0), (-0.7, 0.55, 1.1), (2.6, 0.57, 1.2), (-2.2, 0.54, 0.9), (-1.4, 0.6, 1.0), (1.9, 0.86, 0.8), (-2.7, 0.9, 0.9)):
        q = c.skin((-0.02, y, -0.01), (np.sin(t), 0, np.cos(t)))
        c.blob(q, (0.085 * s, 0.055 * s, 0.045 * s), clay.rotation(yaw=float(np.degrees(t)), roll=rng_.uniform(-30, 30)), k=0.02)
    patted(c, 0.575, (0.31, 0.295), (-0.015, -0.01), 11, 114)
    patted(c, 0.978, (0.145, 0.14), (-0.065, -0.04), 8, 115)
    for t, y, turn, side in ((0.72, 0.72, -0.4, 1), (-1.0, 0.7, 0.5, -1), (1.2, 0.34, 0.2, 1), (-0.45, 0.36, -0.7, -1), (2.9, 0.75, 0.0, 1), (-2.0, 0.3, 0.6, 1)):
        pressed(c, (-0.02, y, -0.01), (np.sin(t), 0.05, np.cos(t)), 0.68, turn, side)
    head = place(balls[2][0], yaw=-6, pitch=9, roll=11)
    c.push(head.at, head.turn)
    c.tube([(-0.1, -0.034, 0.142, 0.014), (-0.07, -0.072, 0.154, 0.026), (0.0, -0.094, 0.162, 0.034), (0.068, -0.074, 0.152, 0.027), (0.1, -0.03, 0.142, 0.014)], 0.012, "carve")
    for s in (-1, 1):  # what the mitten pushed up at its corners
        c.blob((s * 0.118, -0.004, 0.142), (0.026, 0.022, 0.018), k=0.02)
    c.pop()
    f = packed(c, 23, 0.012)
    neck = place((-0.066, 0.968, -0.04), pitch=6, roll=8)
    caps: list[Field] = []
    low = lambda t: 0.052 - 0.026 * np.cos(t - 2.7) + 0.005 * np.sin(3 * t)

    def covered(p: Array) -> Array:
        q = (p - head.at) @ head.turn
        return low(np.arctan2(q[:, 0], q[:, 2])) + 0.026 - q[:, 1]

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(5)
        if not far:
            litter(m, f, (0, 0, 0), 0.1, 0.55, 28, 116, laps[0])
            litter(m, f, (-0.035, 0, -0.025), 0.62, 0.92, 12, 117, laps[1])
        look = lambda x, y: head.way((x, y, 1))
        coal(m, f, head.at, look(-0.40, 0.13), 0.0195, rng, far)
        coal(m, f, head.at, look(0.38, 0.19), 0.0155, rng, far)
        first = len(m.faces)
        carrot(m, f, head.at, look(0.0, -0.08), 0.085, 0.024, far, -0.006, bitten=True, seed=5)
        nose = range(first, len(m.faces))
        biscuit, burnt, jam = (plain(x, "cloth_plain") for x in ("#a8703a", "#7a4722", "#6e1418"))
        for h, x, s in ((0.86, 0.03, 0.0255), (0.725, -0.05, 0.027), (0.42, 0.03, 0.026)):
            if far:
                coal(m, f, (-0.03, h, -0.02), (x, 0, 1), s, rng, far, "#8a5228")
                continue
            uneven = lambda t, h=h: 0.0012 * np.sin(2 * t + 40 * h) + 0.0008 * np.sin(5 * t + 9 * h)
            disc(m, f, (-0.03, h, -0.02), (x, 0, 1), [(0.94 * s, -0.004), (s, 0.0015), (0.96 * s, 0.0055), (0.8 * s, 0.0085), (0.56 * s, 0.0092), (0.42 * s, 0.0072)], "cloth_plain", lambda j: burnt if j < 2 else biscuit, 18, h, uneven)
            disc_ = [(0.43 * s, 0.0070), (0.3 * s, 0.0078), (0.0, 0.0082)]
            q, out = on_skin(f, (-0.03, h, -0.02), (x, 0, 1))
            side = unit(np.cross((0, 1.0, 0), out))
            t = around(18, 0)
            sheet(m, np.array([q + e * (np.cos(t)[:, None] * side + np.sin(t)[:, None] * np.cross(out, side)) + d * out for e, d in disc_]), "glaze", jam)
        green, gold = plain("#2f6a3c", "wool"), plain("#d8b64a", "wool")
        wound(m, f, neck, 0.0, green, far, 0.092, 0.03, lambda t: -0.016 * np.cos(t + 0.5), 6, 0.02)
        striped = lambda s: gold if 0.64 < s < 0.68 or 0.73 < s < 0.77 or 0.82 < s < 0.91 else green
        tail(m, f, neck, 0.0, -0.5, 0.33, striped, far, 0.095, 0.068, 0.1, 6)
        if not far:
            tail(m, f, neck, -0.004, -0.92, 0.23, striped, far, 0.095, 0.062, -0.2, 7, turn=-0.4, rows=18)
        branch(m, [(-0.27, 0.8, 0.0), (-0.42, 0.93, 0.045), (-0.5, 1.08, 0.06), (-0.6, 1.17, 0.05), (-0.67, 1.3, 0.035)], 0.0125, far,
               [[(-0.5, 1.08, 0.06), (-0.485, 1.2, 0.085), (-0.52, 1.3, 0.1)], [(-0.6, 1.17, 0.05), (-0.7, 1.19, 0.07), (-0.77, 1.17, 0.08)], [(-0.42, 0.93, 0.045), (-0.49, 0.94, 0.07), (-0.53, 0.93, 0.075)]], 7, f)
        # The other was the leg of last summer's sunflower.
        branch(m, [(0.2, 0.78, 0.0), (0.39, 0.735, 0.09), (0.5, 0.76, 0.16), (0.61, 0.735, 0.21)], 0.0165, far, [[(0.39, 0.735, 0.09), (0.46, 0.66, 0.15), (0.5, 0.64, 0.17)]], 8, f)
        red, white = plain("#a32626", "wool"), plain("#e6e0d0", "wool")
        spine = [(0.0, 0.1, 0.0, 0.174), (0.004, 0.155, -0.004, 0.16), (0.022, 0.208, -0.01, 0.128), (0.07, 0.243, -0.022, 0.088), (0.13, 0.232, -0.038, 0.056), (0.178, 0.186, -0.054, 0.02)]
        knitted_cap(m, f, head, spine, red, white, far, low, seed=9)
        bobble(m, head.out(np.array((0.2, 0.146, -0.06))), 0.047, white, far, 9)
        own = body(m, f, far, (5200, 240), 0.90, covered, laps)  # the crease under the scarf wants small faces too
        if not far:
            caps.append(settled(tops(m, (-0.4, -0.36), (0.26, 0.28), 0.93, [nose, own]), 0.03, round_=0.03, lip=0.003, steep=0.85, seed=22, least=0.03, sink=0.004, bumps=0.16, size=0.09, ragged=0.016,
                                keep=lambda x, z, y: np.where(y > 1.2, 1.0, 0.4) * np.clip(1.0 - 0.4 * np.sin(x * 23 + 1) * np.sin(z * 19), 0.4, 1.2)))
        fallen(m, caps[0], 60 if far else 850, far)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.45, 1.4)
    return a


def snowman_small() -> Asset:
    """The youngest one's, who is four and wanted one of her own beside the big one: two balls, because the third fell apart, patted all over with bare hands until they were called in. Eyes are bottle caps from under the van's seat,
    a blue one and a red one, the nose the bitten-off end of the other one's carrot, and on his head goes her pail from the beach, so far down that he has to look up."""
    a = Asset("snowman_small")
    c = Sculpt((-0.36, -0.08, -0.36), (0.36, 0.66, 0.36), 0.0065)
    balls = (((0, 0.185, 0), (0.232, 0.2, 0.226)), ((0.026, 0.478, 0.012), (0.146, 0.13, 0.142)))
    trodden(c, (0.215, 0.21), 120, 0.035, 0.08)
    for (at, r), t, k in zip(balls, (clay.rotation(roll=6), clay.rotation(roll=-7, pitch=6)), (0.05, 0.012)):
        ball(c, at, r, t, k)
    laps = [rolled(c, *balls[0], 121, 0.013, 2.4), rolled(c, *balls[1], 122, 0.006, 2.2)]
    patted(c, 0.366, (0.098, 0.095), (0.014, 0.008), 7, 123, 0.5)
    for t, y, turn, side in ((0.55, 0.22, 0.2, 1), (-0.6, 0.2, -0.3, -1), (0.0, 0.13, 0.9, 1), (1.6, 0.23, 0.0, 1), (-1.7, 0.2, 0.3, -1), (2.7, 0.2, -0.2, 1), (-2.6, 0.25, 0.3, 1)):
        pressed(c, (0, y, 0), (np.sin(t), 0.1, np.cos(t)), 0.5, turn, side)
    for t in (1.15, -1.2, 2.6):
        pressed(c, balls[1][0], (np.sin(t), 0.0, np.cos(t)), 0.5, 0.0, 1 if t > 0 else -1)
    f = packed(c, 31, 0.0065)
    head = place(balls[1][0], yaw=3, pitch=9, roll=-7)
    pail = head.up(seat(f, head, 0.087) - 0.008, clay.rotation(roll=-8, pitch=-13))
    caps: list[Field] = []

    def covered(p: Array) -> Array:
        q = (p - pail.at) @ pail.turn
        return np.maximum(np.hypot(q[:, 0], q[:, 2]) - 0.082, 0.004 - q[:, 1])

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(9)
        if not far:
            litter(m, f, (0, 0, 0), 0.06, 0.32, 15, 124, laps[0])
        look = lambda x, y: head.way((x, y, 1))
        for x, y, color in ((-0.42, 0.10, "#2a4f9a"), (0.44, 0.16, "#a32020")):
            if far:
                coal(m, f, head.at, look(x, y), 0.015, rng, far, color)
                continue
            # Crimped twenty-one times all round, as every bottle cap.
            disc(m, f, head.at, look(x, y), [(0.0158, -0.001), (0.0156, 0.0012), (0.0142, 0.0042), (0.0126, 0.0056), (0.0108, 0.006), (0.0, 0.0062)], "paint", plain(color, "paint"), 42, 0, lambda t: 0.0008 * np.cos(21 * t))
        first = len(m.faces)
        carrot(m, f, head.at, look(0.05, -0.12), 0.05, 0.0125, far, 0.004, seed=8)
        nose = range(first, len(m.faces))
        if not far:
            for i, t in enumerate(np.linspace(-0.42, 0.40, 5)):  # raisins
                coal(m, f, head.at, look(t, -0.46 + (0.03, -0.05, -0.03, -0.06, 0.05)[i]), 0.0062, rng, far, "#3a2018", 0.1)
        branch(m, [(-0.16, 0.29, 0.03), (-0.28, 0.315, 0.075), (-0.34, 0.28, 0.1), (-0.4, 0.285, 0.12)], 0.0075, far, [[(-0.28, 0.315, 0.075), (-0.33, 0.37, 0.09), (-0.37, 0.39, 0.1)]], 10, f)
        branch(m, [(0.16, 0.27, 0.03), (0.265, 0.34, 0.05), (0.3, 0.42, 0.055), (0.36, 0.49, 0.06)], 0.0065, far, [[(0.3, 0.42, 0.055), (0.29, 0.48, 0.07), (0.3, 0.52, 0.08)]], 11, f)
        blue, bone, a_ = plain("#2458b0"), plain("#e8e4da"), around(12 if far else 36)
        rows = [(0.0885, 0.004), (0.0915, 0.0), (0.0935, 0.003), (0.0935, 0.011), (0.0915, 0.014), (0.0885, 0.0145), (0.0855, 0.045), (0.0868, 0.047), (0.0868, 0.052), (0.0848, 0.054), (0.0735, 0.136), (0.0705, 0.141), (0.066, 0.1425), (0.063, 0.14), (0.0, 0.1395)]
        sheet(m, np.array([ring(pail, a_, np.full(len(a_), r), y) for r, y in (rows if not far else [rows[1], rows[10], rows[-1]])]), "plastic", blue)
        own = body(m, f, far, (3700, 180), None, covered, laps)
        if not far:
            sheet(m, np.array([ring(pail, a_, np.full(36, r), y) for r, y in ((0.0885, 0.004), (0.084, 0.03))]), "plastic", tuple(np.array(blue) * (0.6, 0.6, 0.6, 1)), flip=True)
            # Its handle has swung down over the forehead's side and hangs from two ears.
            t = np.linspace(0, np.pi, 16)
            hang = np.stack([0.0965 * np.cos(t), 0.007 - 0.062 * np.sin(t), -0.094 * np.sin(t) ** 0.8], -1)
            swept(m, pail.out(hang), 0.003, "plastic", bone, 7)
            for s in (-1, 1):
                swept(m, pail.out(np.array([(s * 0.0925, 0.007, 0), (s * 0.097, 0.007, 0), (s * 0.1005, 0.007, 0)])), np.array([0.0075, 0.0075, 0.006]), "plastic", blue, 12)
            caps.append(settled(tops(m, (-0.13, -0.15), (0.19, 0.17), 0.5, [nose, own], 0.005), 0.03, round_=0.03, lip=0.004, steep=0.9, seed=125, least=0.03, sink=0.003, bumps=0.14, size=0.07, ragged=0.008))
        fallen(m, caps[0], 50 if far else 620, far)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.24, 0.72)
    return a


def snowman_watching() -> Asset:
    """Alone in the park, facing the houses. Whoever made him was grown up, was by himself, and took a long time: every ball is stroked smooth from above to below with one bare right hand, no grass is left in him, nothing is crooked.
    Nothing about him is wrong: he only stands very straight, has both eyes exactly level and a little too deep, no mouth to speak of, and his head is bent forward by a few degrees, as one does to see better.
    The snow lies on his hat and his shoulders as on a fence; from the brim over his eyes it is gone."""
    a = Asset("snowman_watching")
    c = Sculpt((-0.52, -0.1, -0.52), (0.52, 1.72, 0.54), 0.0095)
    balls = (((0, 0.375, 0), (0.352, 0.42, 0.348)), ((0, 0.985, 0.0), (0.258, 0.3, 0.246)), ((0, 1.428, 0.055), (0.162, 0.186, 0.166)))
    trodden(c, (0.335, 0.33), 130, 0.04)
    for (at, r), t, k in zip(balls, (None, None, clay.rotation(pitch=-11)), (0.06, 0.045, 0.02)):
        ball(c, at, r, t, k)
    for y, r, n in ((0.745, 0.225, 12), (1.262, 0.115, 8)):  # the joints filled and drawn smooth
        c.ring((0, y, 0.0 if y < 1 else 0.02), (r, r), (0.04, 0.045), k=0.05)
        del n
    # One hand's width beside the other, always downwards.
    rng_ = np.random.default_rng(131)
    for (at, r), n, long in ((balls[0], 15, 0.3), (balls[1], 12, 0.24)):
        for i in range(n):
            t = (i + rng_.uniform(-0.2, 0.2)) / n * TURN
            o, y = np.array([np.sin(t), 0, np.cos(t)]), at[1] + r[1] * rng_.uniform(0.35, 0.55)
            p = [c.skin((at[0], y - long * s, at[2]), tuple(o)) for s in (0, 0.35, 0.7, 1.0)]
            c.limb([(*(q + o * w * 0.86), w) for q, w in zip(p, (0.03, 0.042, 0.04, 0.03))], 0.02, "carve")
    head = place(balls[2][0], pitch=-11)
    c.push(head.at, head.turn)
    for s in (-1, 1):
        c.blob((s * 0.062, 0.03, 0.158), (0.038, 0.034, 0.046), k=0.03, mode="carve")
    c.pop()
    eyes = [head.out(np.array((s * 0.062, 0.03, 0.121))) for s in (-1, 1)]
    f = packed(c, 47, 0.0035)
    hat = place(head.at, pitch=-4).up(seat(f, head, 0.098) - 0.004)
    neck = place((0, 1.262, 0.022), pitch=-6)
    caps: list[Field] = []

    def covered(p: Array) -> Array:
        q = (p - hat.at) @ hat.turn
        return np.maximum(np.hypot(q[:, 0], q[:, 2]) - 0.086, 0.012 - q[:, 1])

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(12)
        v, t = ico(0 if far else 2)
        t = t[v[t][:, :, 2].max(1) > -0.2]
        for e in eyes:
            m.triangles_of(blender_(e + v * 0.0205), t, ["glass_dark"] * len(t), np.full((len(t), 3, 4), (0.5, 0.5, 0.5, 0)), blender_(v))
        look = lambda x, y: head.way((x, y, 1))
        first = len(m.faces)
        carrot(m, f, head.at, look(0.0, -0.09), 0.2, 0.0175, far, 0.012, seed=3)
        nose = range(first, len(m.faces))
        if not far:
            for t_ in np.linspace(-0.2, 0.2, 4):
                coal(m, f, head.at, look(t_, -0.52), 0.0072, rng, far)
        for h in (1.13, 0.99, 0.85, 0.71):
            coal(m, f, (0, h, 0), (0, 0, 1), 0.0155, rng, far)
        grey = plain("#3a3f4c", "wool")
        wound(m, f, neck, 0.0, grey, far, 0.082, 0.024, seed=13)
        dark = tuple(np.array(grey) * (0.72, 0.72, 0.72, 1))
        tail(m, f, neck, 0.0, 0.3, 0.5, lambda s: dark if 0.88 < s < 0.93 else grey, far, 0.105, 0.05, 0.0, 13, rows=23)
        if not far:
            tail(m, f, neck, -0.01, -0.28, 0.42, lambda s: dark if 0.88 < s < 0.93 else grey, far, 0.105, 0.042, 0.0, 14)
        # Arms straight down, long, with one finger too many.
        for s in (-1, 1):
            hand = [[(s * 0.425, 0.53, 0.115), (s * (0.425 + dx), 0.43, 0.135 + dz), (s * (0.425 + dx * 1.6), 0.335 + 0.4 * abs(dx), 0.165 + dz)] for dx, dz in ((-0.034, 0.02), (-0.012, 0.034), (0.012, 0.03), (0.034, 0.016), (0.05, -0.012))]
            branch(m, [(s * 0.2, 1.1, 0.0), (s * 0.33, 0.995, 0.035), (s * 0.405, 0.78, 0.065), (s * 0.425, 0.53, 0.115)], 0.013, far, hand, 14 + s, f)
        # An old man's hat, set dead straight, brushed.
        felt, band = plain("#4a4038", "cloth_plain"), plain("#1c1a1b", "cloth_plain")
        brim(m, hat, (0.097, 0.111), (0.153, 0.17), lambda t: 0.013 * np.sin(t) ** 2 - 0.012 * np.clip(np.cos(t), 0, 1) ** 2 + 0.008 * np.clip(-np.cos(t), 0, 1) ** 2, felt, far, 0.004)
        pinch = lambda p, t: 0.02 * np.clip((p[:, 1] - 0.045) / 0.06, 0, 1) * (np.exp(-((np.angle(np.exp(1j * (t - 0.62))) / 0.33) ** 2)) + np.exp(-((np.angle(np.exp(1j * (t + 0.62))) / 0.33) ** 2)))
        rows = [(1.0, 0.0), (0.975, 0.01), (0.965, 0.03), (0.95, 0.055), (0.925, 0.08), (0.89, 0.1), (0.83, 0.114), (0.74, 0.1215), (0.6, 0.124), (0.42, 0.124), (0.22, 0.124), (0.0, 0.124)] if not far else [(1, 0), (0.94, 0.06), (0.8, 0.117), (0, 0.11)]
        crown(m, hat, (0.097, 0.111), rows, pinch, felt, far, sink=lambda x, z: 0.026 * np.exp(-((x / 0.03) ** 2)) * np.clip(1.1 - (z / 0.1) ** 2, 0, 1) + 0.09 * np.clip(-z, 0, 1))
        own = body(m, f, far, (4000, 250), 1.262, covered)
        if not far:
            crown(m, hat, (0.0988, 0.1128), [(0.965, 0.004), (0.982, 0.007), (0.968, 0.034), (0.95, 0.037)], pinch, band, far)
            bare = lambda x, z, y: np.where(y > 1.45, np.where((y < hat.at[1] + 0.06) & (z > hat.at[2] + 0.1), np.clip((np.abs(x) - 0.05) / 0.03, 0, 1), np.where(y < hat.at[1] + 0.06, 0.8 + 3 * x, 1)), 0.55)
            caps.append(settled(tops(m, (-0.25, -0.23), (0.25, 0.27), 1.2, [nose, own], close=(10, hat.at[1] + 0.07)), 0.034, round_=0.024, lip=0.006, steep=2.2, seed=23, least=0.0, sink=0.003, bumps=0.08, size=0.1, ragged=0.004, keep=bare))
        fallen(m, caps[0], 70 if far else 1050, far)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.38, 1.9)
    return a


def snowfort() -> Asset:
    """A curved wall of blocks cut with a bucket, a gap to duck through, a heap of snowballs, a hockey stick for a flag."""
    a = Asset("snowfort")
    c = Sculpt((-1.75, -0.12, -1.15), (1.75, 1.15, 1.25), 0.0185)
    rng = np.random.default_rng(17)
    # The wall runs round the front in a horseshoe; blocks in courses, higher at the corners.
    for row in range(4):
        n = 13
        for i in range(n):
            t = (i + 0.5 * (row % 2)) / (n - 1) * 3.7 - 1.85
            if abs(t) > 1.9:
                continue
            crest = 3.1 + 0.8 * (abs(abs(t) - 0.85) < 0.35) - 1.5 * (abs(t) > 1.55) - 1.3 * (abs(t) < 0.2)
            if row > crest + rng.uniform(-0.35, 0.35):
                continue
            rx, rz = 1.38, 1.0
            at = (rx * np.sin(t) + rng.normal(0, 0.012), 0.1 + row * 0.205, rz * np.cos(t) - 0.15 + rng.normal(0, 0.012))
            own = np.random.default_rng(1000 + row * 40 + i)  # what the plan of the wall draws stays as it was
            slump = own.uniform(0.2, 1.0) * max(0, row - 0.5)
            at = (at[0] * (1 + 0.012 * slump), at[1] - 0.012 * slump, at[2] * (1 + 0.012 * slump))
            c.block(at, (0.178 + own.uniform(-0.02, 0.012), 0.099 - 0.004 * slump, 0.14 - 0.012 * row), clay.rotation(yaw=np.degrees(np.arctan2(np.sin(t) / rx, np.cos(t) / rz)) + own.normal(0, 4.5), roll=own.normal(0, 2 + 2.2 * slump), pitch=own.normal(0, 2) - 3.5 * slump),
                    round_=0.017 + 0.007 * row, k=0.004)
            # Behind the joints it is one wall: no daylight between blocks.
            c.block((at[0] * 0.985, at[1] - 0.02, at[2] * 0.985), (0.2, 0.108, 0.06), clay.rotation(yaw=np.degrees(np.arctan2(np.sin(t) / rx, np.cos(t) / rz))), round_=0.03, k=0.02)
    # A bank thrown up against its foot, that runs out into the lawn.
    x, y, z = c.axes()
    flat, run = (c.shape[0], 1, c.shape[2]), np.linspace(-1.85, 1.85, 90)
    line = np.min([np.hypot(x - 1.4 * np.sin(t), z + 0.15 - 1.02 * np.cos(t)) for t in run], 0)
    big, small = clay.noise(flat, 0.3, c.h, rng), clay.noise(flat, 0.09, c.h, rng)
    away = np.clip(1 - (line - 0.1) / (0.26 * (1 + 0.45 * big)), 0, 1.1)
    high = 0.13 * away**1.8 * (1 + 0.35 * big + 0.3 * small) - 0.012 - 0.55 * np.maximum(line - 0.3, 0)
    c._mix((slice(None),) * 3, ((y - high) * 0.75).astype(np.float32), 0.06, "add")
    c.block((0.62, 0.075, 1.12), (0.17, 0.095, 0.115), clay.rotation(yaw=34, roll=17, pitch=-9), round_=0.024, k=0.03)
    c.blob((0.92, 0.0, 1.09), (0.12, 0.075, 0.09), k=0.05)
    f = packed(c, 19, 0.0055)
    cap = settled(f, 0.04, round_=0.05, lip=0.012, steep=0.8, seed=20, least=0.07, ragged=0.03, keep=lambda x, z, y: (y > 0.16) * 1.0)
    soft_ = Field(clay.blur(f.f, 5) - 0.006, f.lo, f.h)

    def draw(m: Fine, far: bool) -> None:
        lay(m, soft_ if far else f, 900 if far else 5200, "snow", far=far, shade=lambda p, n: 0.72 + 0.28 * np.clip(f.at(p + n * 0.035) / 0.035, 0, 1))
        blue = plain("#2c5f9c")
        if not far:
            snowed(m, f, 1100, cap)
            # The pail the blocks were cut with, one block still in it.
            m_ = Place(np.array((-0.55, 0.082, 0.05)), clay.rotation(yaw=-62) @ clay.rotation(pitch=-81.5))
            t = around(40)
            sheet(m, np.array([ring(m_, t, np.full(40, r), y) for r, y in ((0.0, 0.004), (0.078, 0.004), (0.08, 0.0), (0.0845, 0.002), (0.086, 0.008), (0.1085, 0.196), (0.113, 0.198), (0.1155, 0.202), (0.1155, 0.214), (0.113, 0.217), (0.109, 0.216), (0.1065, 0.196))]), "plastic", blue)
            sheet(m, np.array([ring(m_, t, r * (1 + 0.03 * np.sin(3 * t) + 0.02 * np.sin(7 * t + 2)), y + 0.006 * np.sin(2 * t + 3 * r)) for r, y in ((0.107, 0.186), (0.101, 0.199), (0.085, 0.206), (0.05, 0.204), (0.0, 0.2))]), "snow", (0.5, 0.5, 0.5, 0.0))
        r = np.random.default_rng(3)
        heap = [(x, y, 0.045) for x in (0.42, 0.54, 0.66) for y in (0.02, 0.14)] + [(0.48, 0.08, 0.135), (0.6, 0.08, 0.135), (0.54, 0.08, 0.22)]
        v, faces = ico(0 if far else 2)
        for x, y, z in heap[: 9 if not far else 3]:
            s = 0.062 * r.uniform(0.9, 1.1) * (1.5 if far else 1)
            # Squeezed in two hands: a waist where the palms met.
            dents, off = unit(r.normal(size=(6, 3))), r.uniform(0.8, 0.95, 6)
            cuts = np.concatenate([np.ones((len(v), 1)), np.where(v @ dents.T > 0.1, off / np.maximum(v @ dents.T, 0.1), 9)], 1)
            p = v * (-np.log(np.exp(-cuts * 12).sum(1)) / 12)[:, None] * s * r.uniform(0.94, 1.06, 3)
            n = np.zeros_like(p)
            for k in range(3):
                np.add.at(n, faces[:, k], np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]))
            m.triangles_of(p + (x + r.normal(0, 0.008), y, z), faces, ["snow"] * len(faces), np.full((len(faces), 3, 4), (0.5, 0.5, 0.5, 0)), unit(n))
        # Hockey stick with a red mitten on top.
        m.push((-1.08, -0.6, 0.5), roll=9, pitch=-6)
        soft_box(m, (-0.0145, -0.01, 0.2), (0.0145, 0.01, 0.86), 0.004, "oak", (0.5, 0.5, 0.5, 0.0), far, 1)
        red, cuff = plain("#a02a2a", "wool"), plain("#d9d0bc", "wool")
        if not far:
            # Black tape, wound by a boy: every turn a little over the last.
            turns = [(0.0163 + 0.0006 * (k % 2), 0.62 + 0.011 * (k - (k % 2)) + 0.0005 * (k % 2)) for k in range(26)]
            t = around(16)
            square = 1 / np.maximum(np.abs(np.sin(t)) / 1.0, np.abs(np.cos(t)) / 0.72) ** 0.8
            sheet(m, np.array([np.stack([np.sin(t) * w * square, np.full(16, h), np.cos(t) * w * square], -1) for w, h in [*turns[::2], turns[-1]]]), "cloth_plain", plain("#1c1c20", "cloth_plain"))
        mitten(m, [(0, 0, 0.775), (0.004, -0.004, 0.87), (0.022, -0.02, 0.985)], 0.86, red, cuff, 1, 0.5, 18, far, cuff)
        m.pop()
    both(a, draw, 0)
    for t0, t1 in ((-1.85, -1.2), (-1.2, -0.5), (-0.5, 0.5), (0.5, 1.2), (1.2, 1.85)):
        o = [(1.38 * np.sin(t) * k, -(1.0 * np.cos(t) * k - 0.15)) for t, k in ((t0, 1.13), (t1, 1.13), (t1, 0.87), (t0, 0.87))]
        a.solid_poly(o, 0.85)
    return a


def make_angel(name: str, size: float, seed: int) -> Asset:
    """Pressed into the lawn. The ground picture is flat here, so the dent is built upward: a rim of pushed-up snow about 4 cm high that runs out to nothing, and inside it the
    print's floor a hair above the ground, darker where it was packed."""
    a = Asset(name)
    h = 0.0164
    x, y = np.meshgrid(np.arange(-1.15, 1.151, h), np.arange(-1.15, 1.151, h), indexing="ij")
    p = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], -1)
    shapes = [strand([(0, 0.80, 0, 0.125), (0, 0.83, 0, 0.125)]), strand([(0, 0.52, 0, 0.19), (0, 0.1, 0, 0.175), (0, -0.1, 0, 0.17)])]
    # Wings: arms swept from hip to over the shoulder; gown: legs opened and closed.
    for s in (-1, 1):
        for deg in np.linspace(-38, 36, 9):
            t = np.radians(deg)
            shapes.append(strand([(s * 0.13, 0.55, 0, 0.075), (s * (0.13 + 0.62 * np.cos(t)), 0.55 + 0.62 * np.sin(t), 0, 0.072 + 0.012 * (abs(deg) > 30))]))
        for deg in np.linspace(3, 27, 5):
            t = np.radians(deg)
            shapes.append(strand([(s * 0.07, -0.02, 0, 0.1), (s * (0.07 + 0.82 * np.sin(t)), -0.02 - 0.82 * np.cos(t), 0, 0.085)]))
    d = np.min([s(p) for s in shapes], 0).reshape(x.shape)
    rng = np.random.default_rng(seed)
    big, small = clay.noise((*x.shape, 1), 0.23, h, rng)[..., 0], clay.noise((*x.shape, 1), 0.07, h, rng)[..., 0]
    fine = clay.noise((*x.shape, 1), 0.036, h, rng)[..., 0]
    d = d + 0.022 * big + 0.013 * small + 0.005 * fine
    # Thrown up in crumbs, high where a heel or a hand pushed, almost nothing elsewhere.
    push = np.clip(0.62 + 0.75 * big + 0.45 * small + 0.3 * fine, 0.12, 1.9)
    rim = 0.042 * np.exp(-(((d - 0.032) / np.where(d < 0.032, 0.026, 0.052)) ** 2)) * push + 0.016 * np.exp(-(np.maximum(d, 0) / 0.1) ** 2)
    # Ridges left between the strokes, and the floor.
    stroke = np.zeros_like(d)
    for s in (-1, 1):
        ax, ay = x * s - 0.13, y - 0.55
        r, t = np.hypot(ax, ay), np.degrees(np.arctan2(ay, ax))
        stroke += np.clip((r - 0.12) / 0.2, 0, 1) * (np.abs(t) < 44) * (0.5 + 0.5 * np.cos(np.radians(t) * 21))
        bx, by = x * s - 0.07, -(y + 0.02)
        r2, t2 = np.hypot(bx, by), np.degrees(np.arctan2(bx, by))
        stroke += np.clip((r2 - 0.15) / 0.2, 0, 1) * (t2 > 0) * (t2 < 32) * (0.5 + 0.5 * np.cos(np.radians(t2) * 26))
    floor = 0.004 + 0.011 * stroke * (1 + 0.4 * small) + 0.003 * (1 + small)
    # The gown's middle, where the legs never went.
    k = np.clip((d + 0.012) / 0.03, 0, 1)
    k = k * k * (3 - 2 * k)
    z = floor * (1 - k) + rim * k
    out = d > 0.19
    z = np.where(out, -0.02, z - 0.012 * np.clip((d - 0.1) / 0.09, 0, 1))

    def draw(m: Fine, far: bool) -> None:
        step = 3 if far else 1
        n = x.shape[0]
        i = np.arange(0, n - step, step)
        zz, dd = z, d
        keep = lambda i_, j_: dd[i_ : i_ + step + 1, j_ : j_ + step + 1].min() < 0.17
        idx = np.arange(n * n).reshape(n, n)
        quads = [(idx[u, v], idx[u + step, v], idx[u + step, v + step], idx[u, v + step]) for u in i for v in i if keep(u, v)]
        used, q = np.unique(np.array(quads), return_inverse=True)
        v3 = np.stack([x.ravel(), y.ravel(), zz.ravel()], -1)[used] * (size, size, 1)
        v3, f3 = thin(v3, q.reshape(-1, 4), 480 if far else 4600)
        gx, gy = np.gradient(zz, h * size)
        def sample(q_: np.ndarray, w: np.ndarray) -> np.ndarray:
            c = np.clip((v3[:, :2] / size + 1.15) / h, 0, n - 1.001)
            b = c.astype(int)
            u = c - b
            return sum(w[b[:, 0] + e0, b[:, 1] + e1] * (u[:, 0] if e0 else 1 - u[:, 0]) * (u[:, 1] if e1 else 1 - u[:, 1]) for e0 in (0, 1) for e1 in (0, 1))
        nx, ny = sample(v3, gx), sample(v3, gy)
        normal = np.stack([-nx, -ny, np.ones(len(v3))], -1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        dark = 1 - 0.22 * np.clip(-sample(v3, d) / 0.04, 0, 1)
        tint = np.concatenate([np.repeat((0.5 * dark)[f3][..., None], 3, 2), np.zeros((len(f3), 3, 1))], -1)
        m.triangles_of(v3, f3, ["snow"] * len(f3), tint, normal)
    both(a, draw, 0)
    return a


def angel() -> Asset:
    return make_angel("angel", 0.86, 41)


def angel_small() -> Asset:
    return make_angel("angel_small", 0.6, 43)


ASSETS = [snowman_a, snowman_b, snowman_small, snowman_watching, snowfort, angel, angel_small]
