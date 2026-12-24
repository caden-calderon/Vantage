"""What cars are put together from: curved outlines, places on a sculpted body found by rays, seals and mouldings swept along them, cushions, banks of snow, frost on glass.
Everything here is in page axes (x to the driver's side, y up, z toward the nose), and only turned over to the kit when it is put into a mesh."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fewer import fewer
from shape import (
    Array,
    Coat,
    Field,
    Fine,
    Fn,
    area,
    blender,
    cut,
    inside,
    np,
    painted,
    refine,
)

Line = Sequence[tuple[float, ...]]
Tint = Sequence[float] | Array


def ease(a: float, b: float, x: Array) -> Array:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def curved(points: Line, step: float = 0.16, arc: int = 6, closed: bool = True) -> Array:
    """Corners (a, b, radius) as a line with every corner rounded off: `arc` pieces for a quarter turn, none longer than `step`."""
    q = np.array([(*p, 0.0)[:3] for p in points], float)
    n, out = len(q), []
    for i in range(n):
        p, r = q[i, :2], q[i, 2]
        if r <= 0 or (not closed and i in (0, n - 1)):
            out.append(p[None])
            continue
        a, b = q[i - 1, :2] - p, q[(i + 1) % n, :2] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        half = np.arccos(np.clip(a @ b, -1, 1)) / 2
        if half > 1.55:
            out.append(p[None])
            continue
        t = min(r / np.tan(half), 0.49 * min(la, lb))
        mid = p + (a + b) / np.linalg.norm(a + b) * t / np.cos(half)
        u, v = p + a * t - mid, p + b * t - mid
        turn = np.pi - 2 * half
        s = np.linspace(0, 1, max(2, int(np.ceil(arc * turn / (np.pi / 2)))) + 1)[:, None]
        out.append(mid + (np.sin((1 - s) * turn) * u + np.sin(s * turn) * v) / np.sin(turn))
    line = np.vstack(out)
    more = []
    for i in range(len(line) - (not closed)):
        a, b = line[i], line[(i + 1) % len(line)]
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        more.append(a + (b - a) * (np.arange(k) / k)[:, None])
    if not closed:
        more.append(line[-1:])
    line = np.vstack(more)
    keep = np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]
    return line[keep]


def within(line: Array) -> Callable[[Array], Array]:
    """Distance to a closed outline on a plane, negative inside; for (n, 2). Beyond a hand's breadth from it only roughly, which is much quicker."""
    own, lo, hi = inside([tuple(p) for p in line], (0, 1)), line.min(0), line.max(0)

    def fn(q: Array) -> Array:
        q = np.asarray(q, float)
        out = np.linalg.norm(np.maximum(np.maximum(lo - q, q - hi), 0), axis=1)
        near = out < 0.12
        out[near] = own(q[near])
        return out
    return fn


def fill(line: Array, nu: int, nv: int) -> Array:
    """A grid (nv+1, nu+1, 2) laid into an outline, row by row from its foot; closer rows where its corners are."""
    lo, hi = line[:, 1].min(), line[:, 1].max()
    v = np.linspace(0, 1, nv + 1)
    v = 0.55 * v + 0.45 * (0.5 - 0.5 * np.cos(np.pi * v))
    rows, a, b = [], line, np.roll(line, -1, 0)
    for y in lo + (hi - lo) * np.clip(v, 0.002, 0.998):
        on = (a[:, 1] > y) != (b[:, 1] > y)
        x = a[on, 0] + (b[on, 0] - a[on, 0]) * (y - a[on, 1]) / (b[on, 1] - a[on, 1])
        rows.append(np.stack([np.linspace(x.min(), x.max(), nu + 1), np.full(nu + 1, y)], -1))
    return np.array(rows)


# --- Into the mesh
def put(m: Fine, v: Array, faces: Sequence[Sequence[int]], mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), smooth: bool = True) -> None:
    m.add(blender(np.asarray(v, float).reshape(-1, 3)), faces, mat, np.asarray(tint, float), smooth=smooth)


def sheet(m: Fine, p: Array, mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), flip: bool = False, smooth: bool = True, loop: bool = False, only: Array | None = None) -> None:
    """A grid of points (rows, columns, 3); its outside is where columns crossed with rows point. loop: the last column meets the first. only: which of its cells are there."""
    p = np.asarray(p, float)
    r, k = p.shape[:2]
    j, i = np.meshgrid(np.arange(r - 1), np.arange(k if loop else k - 1), indexing="ij")
    n = (i + 1) % k
    f = np.stack([j * k + i, j * k + n, (j + 1) * k + n, (j + 1) * k + i], -1)
    if only is not None:
        f = f[only]
    f = f.reshape(-1, 4)
    if flip:
        f = f[:, ::-1]
    t = np.asarray(tint, float)
    if len(f):
        put(m, p, f.tolist(), mat, t.reshape(-1, 4) if t.ndim == 3 else t, smooth)


def tangents(p: Array, closed: bool) -> Array:
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def ribbon(m: Fine, p: Array, n: Array, profile: Line, mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), closed: bool = True, flip: bool = False) -> None:
    """A moulding along points p on a surface with normals n. profile: (out, up) from its outer edge over its back to its inner edge; out: away from what the line goes round, which it does
    counterclockwise as seen from outside."""
    t = tangents(p, closed)
    out = np.cross(t, n)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    sheet(m, np.array([p + out * a + n * b for a, b in profile]), mat, tint, flip=flip, loop=closed)


def pillow(m: Fine, at: Sequence[float], half: Sequence[float], mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), square: float = 0.45, tip: float = 0.0, nu: int = 12, nv: int = 6, flutes: float = 0.0, turn: float = 0.0) -> None:
    """A stuffed shape: 1 would be round, less is squarer. tip: degrees its top leans back; turn: degrees about the upright. flutes: seams this far apart, sewn down its front."""
    a, b = np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    b[0], b[-1] = b[0] + 1e-9, b[-1] - 1e-9
    p_ = lambda v: np.sign(v) * np.abs(v) ** square
    ca, sa = p_(np.cos(a)), p_(np.sin(a))
    x, z = p_(np.cos(b))[:, None] * ca, p_(np.cos(b))[:, None] * sa
    y = np.repeat(p_(np.sin(b))[:, None], nu, 1)
    v = np.stack([x, y, z], -1) * np.asarray(half, float)
    if flutes:
        v[..., 2] -= np.where(z > 0.2, 0.010 * np.abs(np.cos(np.pi * v[..., 0] / flutes)) ** 6, 0)
    t = np.radians(tip)
    v = np.stack([v[..., 0], v[..., 1] * np.cos(t) + v[..., 2] * np.sin(t), v[..., 2] * np.cos(t) - v[..., 1] * np.sin(t)], -1)
    s = np.radians(turn)
    v = np.stack([v[..., 0] * np.cos(s) + v[..., 2] * np.sin(s), v[..., 1], v[..., 2] * np.cos(s) - v[..., 0] * np.sin(s)], -1)
    sheet(m, (v + np.asarray(at, float))[::-1], mat, tint, loop=True)


def block(m: Fine, lo: Sequence[float], hi: Sequence[float], mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), r: float = 0.0, skip: str = "") -> None:
    """A box between two corners in page axes; with r its edges are bevelled."""
    a, b = np.minimum(lo, hi), np.maximum(lo, hi)
    p, q = (a[0], -b[2], a[1]), (b[0], -a[2], b[1])
    if r:
        m.bevel_box(p, q, r, mat, tint)
    else:
        m.box(p, q, mat, tint, skip)


def rod(m: Fine, points: Line, r: float | Sequence[float], mat: str, sides: int = 6, tint: Tint = (0.5, 0.5, 0.5, 0.0), caps: bool = True) -> None:
    m.tube(blender(np.asarray(points, float)), r, mat, sides, tint, caps)


def bank(m: Fine, p: Array, out: Array, wide: Array | float, high: Array | float, sections: int = 4, sink: float = 0.004) -> None:
    """Snow that lies along a ledge, against what stands behind it. p: along the ledge at its back; out: which way it is open; how wide and high it lies there."""
    k = len(p)
    wide, high = np.broadcast_to(wide, k)[:, None], np.broadcast_to(high, k)[:, None]
    up = np.array([0.0, 1, 0])
    rows = []
    for a in np.linspace(0, np.pi / 2, sections + 1):
        rows.append(p - out * sink + out * wide * np.sin(a) ** 0.8 + up * (high * np.cos(a) ** 0.7 - 0.003 * (a > 1.5)))
    v = np.array(rows)
    # Outward is up and away, whichever way the ledge runs.
    n = np.cross(v[0, k // 2 + 1] - v[0, k // 2 - 1], v[-1, k // 2] - v[0, k // 2])
    sheet(m, v, "snow", flip=n @ (out[k // 2] + up) < 0)


def heap(m: Fine, at: Sequence[float], wide: float, deep: float, high: float, seed: int = 0, nu: int = 14, rings: int = 4, bulge: float = 0.10) -> None:
    """A cushion of snow on something small and level: fullest in the middle, bulging over its edge."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    q = lambda v: np.sign(v) * np.abs(v) ** 0.62
    lean = rng.uniform(0, 6)
    wob = 1 + 0.06 * np.sin(2 * a + rng.uniform(0, 6)) + 0.05 * np.sin(5 * a + rng.uniform(0, 6))
    rows = []
    for t in np.linspace(0, 1, rings + 1):
        r = np.cos(t * np.pi / 2) ** 0.75 if t < 1 else 1e-5
        r = r * (1 + bulge * np.sin(np.pi * min(1, t * 1.8)))
        y = high * np.sin(t * np.pi / 2) ** 0.9 * (1 + 0.08 * np.sin(a + lean) * (t < 1))
        rows.append(np.stack([at[0] + wide * r * q(np.cos(a)) * wob, at[1] + y, at[2] - deep * r * q(np.sin(a)) * wob], -1))
    sheet(m, np.array(rows), "snow", loop=True)


# --- A body and places on it
class Body:
    """A sculpted car and where things go on it. Seen from the side a place is (z, y) as if nose and tail were cut off straight, from ahead or behind (x, y)."""

    def __init__(self, f: Field, half: float, wide: float, bow: tuple[float, float]) -> None:
        self.f, self.half, self.wide, self.bow = f, half, wide, bow

    def bent(self, x: Array, z: Array) -> Array:
        t = np.clip(np.abs(z) / self.half, 0, 1.2)
        return z + np.sign(z) * np.where(z > 0, *self.bow) * (np.abs(x) / self.wide) ** 2.4 * t**2

    def march(self, o: Array, d: Array, reach: float, step: float = 0.012) -> Array:
        """Where rays from outside meet the metal."""
        t = np.arange(0, reach, step)
        p = o[:, None] + t[None, :, None] * d[:, None]
        v = self.f.at(p.reshape(-1, 3)).reshape(len(o), len(t))
        j = np.maximum(1, np.where((v < 0).any(1), (v < 0).argmax(1), len(t) - 1))
        i = np.arange(len(o))
        a, b = v[i, j - 1], v[i, j]
        u = np.clip(a / np.where(np.abs(a - b) < 1e-9, 1, a - b), 0, 1)
        return o + d * (t[j - 1] + u * step)[:, None]

    def flank(self, q: Array, sink: float = 0.0) -> Array:
        """On the driver's side."""
        q = np.asarray(q, float)
        shape, q = q.shape[:-1], q.reshape(-1, 2)
        x, d = np.full(len(q), self.wide), np.tile((-1.0, 0, 0), (len(q), 1))
        for _ in range(3):
            z = q[:, 0].copy()
            for _ in range(4):
                z = q[:, 0] - (self.bent(x, z) - z)
            p = self.march(np.stack([np.full(len(q), self.wide + 0.09), q[:, 1], z], -1), d, 0.9)
            x = p[:, 0]
        if sink:
            p = p - self.normal(p) * sink
        return p.reshape(*shape, 3)

    def end(self, q: Array, sign: int, sink: float = 0.0) -> Array:
        """Seen from ahead (1) or behind (-1)."""
        q = np.asarray(q, float)
        shape, q = q.shape[:-1], q.reshape(-1, 2)
        o = np.stack([q[:, 0], q[:, 1], np.full(len(q), sign * (self.half + 0.09))], -1)
        p = self.march(o, np.tile((0.0, 0, -sign), (len(q), 1)), 2.9, 0.016)
        if sink:
            p = p - self.normal(p) * sink
        return p.reshape(*shape, 3)

    def normal(self, p: Array) -> Array:
        p = np.asarray(p, float)
        return self.f.out(p.reshape(-1, 3), 1.6).reshape(p.shape)


class Round:
    """The nose (1) or tail (-1) unrolled: a place is (s, y), s metres along the metal from the middle, on round the corner and down the flank."""

    def __init__(self, body: Body, sign: int, lo: float, hi: float, back: float = 1.0) -> None:
        self.body, self.sign, self.z0 = body, sign, sign * (body.half - back)
        self.y, self.a = np.linspace(lo, hi, 26), np.linspace(0, np.radians(92), 70)
        y, a = np.meshgrid(self.y, self.a, indexing="ij")
        p = self.ray(a.ravel(), y.ravel()).reshape(*a.shape, 3)
        self.s = np.concatenate([np.zeros((len(self.y), 1)), np.cumsum(np.linalg.norm(np.diff(p, axis=1)[..., [0, 2]], axis=-1), 1)], 1)

    def ray(self, a: Array, y: Array) -> Array:
        d = np.stack([np.sin(a), np.zeros_like(a), self.sign * np.cos(a)], -1)
        o = np.stack([np.zeros_like(a), y, np.full_like(a, self.z0)], -1)
        return self.body.march(o + d * 1.5, -d, 1.3)

    def row(self, y: Array) -> tuple[Array, Array]:
        g = np.clip((y - self.y[0]) / (self.y[1] - self.y[0]), 0, len(self.y) - 1.001)
        return g.astype(int), g - g.astype(int)

    def at(self, q: Array) -> Array:
        q = np.asarray(q, float)
        shape, q = q.shape[:-1], q.reshape(-1, 2)
        i, u = self.row(q[:, 1])
        a = np.array([np.interp(abs(s), self.s[j] * (1 - w) + self.s[j + 1] * w, self.a) for s, j, w in zip(q[:, 0], i, u)])
        p = self.ray(a, q[:, 1])
        p[:, 0] *= np.where(q[:, 0] < 0, -1, 1)
        return p.reshape(*shape, 3)

    def of(self, p: Array) -> Array:
        """(|s|, y) of places near the metal."""
        a = np.arctan2(np.abs(p[:, 0]), self.sign * (p[:, 2] - self.z0))
        i, u = self.row(p[:, 1])
        g = np.clip(a / (self.a[1] - self.a[0]), 0, len(self.a) - 1.001)
        k, w = g.astype(int), g - g.astype(int)
        s = (self.s[i, k] * (1 - w) + self.s[i, k + 1] * w) * (1 - u) + (self.s[i + 1, k] * (1 - w) + self.s[i + 1, k + 1] * w) * u
        # What lies behind the middle of the rays is somewhere else altogether.
        return np.stack([np.where(a > self.a[-1], 9.0, s), p[:, 1]], -1)


def round_the(body: Body, p: Array) -> tuple[Array, Array]:
    """A closed line on the body with its normals, turned so that it runs counterclockwise as seen from outside."""
    n = body.normal(p)
    mid = p.mean(0)
    if np.sum(np.cross(p - mid, np.roll(p, -1, 0) - mid) * n) < 0:
        p, n = p[::-1], n[::-1]
    return p, n


# --- The metal
def skin(m: Fine, field: Field, triangles: int, mat: str, rgb: Sequence[float], coats: Sequence[Coat], far: bool = False, longest: float = 0.42, inward: bool = False,
         wash: Callable[[Array, Array, Array, list[str]], Array] | None = None, drop: Fn | None = None, fine: int = 14000) -> None:
    """As shape.lay, for metal with openings: whatever a coat tagged "hole" covers is left out, and lines much thinner than the faces are followed round their curves. inward: seen from within."""
    used = [c for c in coats if c.far or not far]
    v, f = field.thinned(min(fine, max(6000 if far else 14000, 3 * triangles)))
    for c in used:
        fn = c.spine[0][0] if c.spine else c.fn
        n = len(v)
        v, f = refine(v, f, fn, max(c.size * (1.5 if far else 0.6), field.h))
        v[n:] = field.rest(v[n:], 1)
    for c in used:
        for middle, where in c.spine:
            v, f = cut(v, f, middle, where, 0.15)
        v, f = cut(v, f, c.fn, near=0.02 if c.spine else 0.28, most=0.25 * field.h)
    f = f[area(v[f]) > 1e-10]
    which = painted(v, f, used)
    gone = np.array([c.tag == "hole" for c in used] + [False])[which]
    if drop is not None:
        gone |= (drop(v) < 0)[f].all(1)
    f, which = f[~gone], which[~gone]
    v, f, which = fewer(v, f, which, triangles, longest=longest * (2.4 if far else 1))
    v = field.rest(v, 1)
    n = field.out(v)
    good = np.sort(np.unique(np.sort(f, 1), axis=0, return_index=True)[1])
    f, which = f[good], which[good]
    good = area(v[f]) > 1e-9
    f, which = f[good], which[good]
    if inward:
        f, n = f[:, ::-1], -n
    names = [mat, *(c.mat for c in used)]
    colour = np.array([tuple(rgb)[:3], *(tuple(c.rgb)[:3] for c in used)], float)[which + 1]
    tint = np.concatenate([np.repeat(colour[:, None], 3, 1), np.zeros((len(f), 3, 1))], -1)
    if wash is not None:
        tags = ["", *(c.tag for c in used)]
        tint[..., :3] = np.clip(wash(v[f].reshape(-1, 3), n[f].reshape(-1, 3), tint[..., :3].reshape(-1, 3), [tags[i + 1] for i in np.repeat(which, 3)]), 0, 1).reshape(-1, 3, 3)
    keep, f = np.unique(f, return_inverse=True)
    m.triangles_of(blender(v[keep]), f.reshape(-1, 3), [names[i + 1] for i in which], tint, blender(n[keep]))


def gap(fn: Fn, only: Fn, half: float = 0.0045, color: Sequence[float] = (0.3, 0.3, 0.3)) -> Coat:
    """The dark line between two panels, all the way round fn's outline."""
    return Coat(lambda p: np.maximum(np.abs(fn(p)) - half, only(p)), "rubber", color, 0.075, False, ((fn, only),))


# --- Frost
WHOLE = 0.49
"""The page breaks snow up into grains by its tint's blue: this much is just whole, 0 is gone."""


def rim(m: Fine, line: Array, on: Callable[[Array], Array], reach: Callable[[Array], Array], step: float, far: bool, seed: float, bright: float = 0.44) -> None:
    """Rime grown in from the edge of an upright pane, in one ragged band. On steep faces the page draws snow's grain out into upright streaks, so here the shape itself is ragged and only its
    last centimetre breaks up. line: the pane's outline, on: puts its places on the glass, reach: how far in it has come at each."""
    d = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
    run = np.r_[0, np.cumsum(d)]
    k = max(10, round(run[-1] / step))
    s = np.arange(k) / k * run[-1]
    shut = np.vstack([line, line[:1]])
    p = np.stack([np.interp(s, run, shut[:, i]) for i in (0, 1)], -1)
    # Inward, turning so gently round the corners that it never crosses itself.
    way = line.mean(0) - p
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([-t[:, 1], t[:, 0]], -1) / np.linalg.norm(t, axis=1, keepdims=True)
    n *= np.sign((n * way).sum(1, keepdims=True))
    way = way + 1.5 * n
    for _ in range(4):
        way = 0.25 * np.roll(way, 1, 0) + 0.5 * way + 0.25 * np.roll(way, -1, 0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    rng = np.random.default_rng(int(seed * 97) % 100003)
    lump = rng.uniform(0.45, 1.55, k)
    lump = 0.25 * np.roll(lump, 1) + 0.5 * lump + 0.25 * np.roll(lump, -1)
    deep = np.maximum(reach(p) * lump, 0.008)[:, None]
    rows = [(0.0, WHOLE), (1.0, WHOLE)] if far else [(0.0, WHOLE), (0.5, WHOLE * 0.94), (1.15, 0.01)]
    q = np.array([on(p + way * deep * u) for u, _ in rows])
    tint = np.array([np.tile((bright, bright, b, 0.0), (k, 1)) for _, b in rows])
    # Seen from without, and more simply from within through the other side.
    face = np.cross(q[0, 1] - q[0, 0], q[-1, 0] - q[0, 0])
    away = q.mean((0, 1)) - (0, q[..., 1].mean() - 0.4, 0)
    out = bool(face @ away < 0)
    sheet(m, q, "snow", tint, flip=out, loop=True)
    if not far:
        sheet(m, q[[0, 2]], "snow", np.array([tint[0], tint[1]]) * (0.7, 0.7, 1, 1), flip=not out, loop=True)


NIGHT = (np.array([-1.0, -0.5, -0.10, 0.0, 0.25, 0.7, 1.0]), np.array([(0.34, 0.32, 0.30), (0.62, 0.60, 0.58), (0.80, 0.78, 0.75), (0.09, 0.09, 0.10), (0.12, 0.13, 0.17), (0.34, 0.38, 0.47), (0.46, 0.50, 0.60)]))
"""What bright metal shows by how far it looks up: the trodden dark under the car, snow, the black line of the far side, night, the sky's glow."""


def polish(m: Fine) -> None:
    """The page mirrors next to nothing in chrome, so what it would show is painted onto it. It scales the tint that is there, 0.42 being plain chrome."""
    v = np.vstack(m.verts)
    some = [i for i, x in enumerate(m.mats) if x == "chrome"]
    n = np.zeros_like(v)
    for i in some:
        f = list(m.faces[i])
        a = v[f]
        n[f] += np.cross(a[1] - a[0], a[2] - a[0]) + (np.cross(a[2] - a[0], a[3] - a[0]) if len(f) > 3 else 0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    for i in some:
        f = list(m.faces[i])
        up = m.normals[i][:, 2] if np.abs(m.normals[i]).sum() > 0 else n[f, 2]
        t = np.array(m.tints[i], float)
        t[:, :3] = np.clip(t[:, :3] / 0.42 * np.stack([np.interp(up, NIGHT[0], NIGHT[1][:, k]) for k in range(3)], -1), 0, 1)
        m.tints[i] = t


def frost(m: Fine, p: Array, much: Array, bright: float = 0.44, both: bool = True) -> None:
    """Rime on glass: a sheet of points with how thickly it is covered at each, 0 to 1. Drawn as snow whose grains thin out where there is less of it; what is bare is left out."""
    much = np.clip(much, 0, 1)
    cell = np.maximum(np.maximum(much[:-1, :-1], much[1:, :-1]), np.maximum(much[:-1, 1:], much[1:, 1:])) > 0.02
    t = np.stack([np.full_like(much, bright), np.full_like(much, bright), WHOLE * much, np.zeros_like(much)], -1)
    n = np.cross(p[0, -1] - p[0, 0], p[-1, 0] - p[0, 0])
    away = p.mean((0, 1)) - (0, p[..., 1].mean() - 0.4, 0)
    out = bool(n @ away < 0)
    sheet(m, p, "snow", t, flip=out, only=cell)
    if both:
        sheet(m, p, "snow", t * (0.7, 0.7, 1, 1), flip=not out, only=cell)
