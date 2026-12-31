"""The metal of a car as exact surfaces. A body is two boxes with curved walls, what is under the windows and what is above, each given by its outline from the side, its section and its plan; every
place on it and every normal is worked out from those, never read off a grid, so paint shows one clean line of light along a shoulder however few faces there are.

It is laid out flat in four charts: a wall and a top for each box. A wall is unrolled from the middle of the nose round the corner, along the flank, round to the middle of the tail (U metres, y); a top is
seen from above (x, z). In each, outlines of doors, windows and lamps are lines the faces must keep to. Only the driver's half is made; the other is its mirror image.
Page axes: x to the driver's side, y up, z toward the nose."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from car_parts import curved, ease
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from shape import Array, Fine, blender, np

Line = Sequence[tuple[float, ...]]
Fn = Callable[[Array], Array]


# --- Curves and functions
class Bends:
    """A line of straight pieces, each corner eased over its own half width: (at, value, half width)."""

    def __init__(self, points: Line) -> None:
        q = np.array([(*p, 0.02)[:3] for p in points], float)
        m = np.diff(q[:, 1]) / np.diff(q[:, 0])
        self.x0, self.v0, self.m0 = q[0, 0], q[0, 1], m[0]
        self.at, self.turn, self.half = q[1:-1, 0], np.diff(m), np.maximum(q[1:-1, 2], 1e-4)

    def __call__(self, x: Array) -> Array:
        x = np.asarray(x, float)
        out = self.v0 + self.m0 * (x - self.x0)
        for a, k, h in zip(self.at, self.turn, self.half, strict=True):
            t = x - a
            out = out + k * np.where(t <= -h, 0, np.where(t >= h, t, (t + h) ** 2 / (4 * h)))
        return out


class Outline:
    """Distance to a closed line of corners (a, b, radius), each rounded by a true arc; negative inside. Corners without a radius get one of 3 mm."""

    def __init__(self, corners: Line) -> None:
        q = np.array([(*p, 0.0)[:3] for p in corners], float)
        if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
            q = q[::-1]
        n = len(q)
        self.arcs, ends = [], []
        for i in range(n):
            p, r = q[i, :2], max(q[i, 2], 0.003)
            a, b = q[i - 1, :2] - p, q[(i + 1) % n, :2] - p
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            a, b = a / la, b / lb
            half = np.arccos(np.clip(a @ b, -1, 1)) / 2
            if half > 1.569:
                ends.append((p, p))
                continue
            t = min(r / np.tan(half), 0.49 * min(la, lb))
            r = t * np.tan(half)
            mid = p + (a + b) / np.linalg.norm(a + b) * t / np.cos(half)
            # Which way it turns: a corner that points in curves the other way.
            out = a[0] * b[1] - a[1] * b[0] < 0
            self.arcs.append((mid, r, (p - mid) / np.linalg.norm(p - mid), np.cos(np.pi / 2 - half), 1.0 if out else -1.0))
            ends.append((p + a * t, p + b * t))
        self.lines = [(ends[i][1], ends[(i + 1) % n][0]) for i in range(n) if np.linalg.norm(ends[(i + 1) % n][0] - ends[i][1]) > 1e-9]

    def __call__(self, a: Array, b: Array) -> Array:
        best, sign = np.full(np.shape(a), 1e9), np.ones(np.shape(a))
        for u, v in self.lines:
            d = v - u
            long = np.hypot(*d)
            d = d / long
            wa, wb = a - u[0], b - u[1]
            t = np.clip(wa * d[0] + wb * d[1], 0, long)
            e = np.hypot(wa - t * d[0], wb - t * d[1])
            near = e < best
            best = np.where(near, e, best)
            sign = np.where(near, np.where(wa * d[1] - wb * d[0] > 0, 1.0, -1.0), sign)
        for mid, r, way, least, turn in self.arcs:
            wa, wb = a - mid[0], b - mid[1]
            long = np.hypot(wa, wb)
            e = np.where(wa * way[0] + wb * way[1] >= least * long - 1e-9, np.abs(long - r), 1e9)
            near = e <= best + 1e-9
            best = np.where(near, e, best)
            sign = np.where(near, np.where(long > r, turn, -turn), sign)
        return best * sign


class Table:
    """An Outline read off a grid of 8 mm: near enough for a ray on its way, many times quicker."""

    def __init__(self, fn: Outline, lo: tuple[float, float], hi: tuple[float, float], h: float = 0.008) -> None:
        self.lo, self.h = lo, h
        a, b = (np.arange(lo[i], hi[i] + h, h) for i in range(2))
        self.f = fn(*np.meshgrid(a, b, indexing="ij"))

    def __call__(self, a: Array, b: Array) -> Array:
        g, e = np.clip((a - self.lo[0]) / self.h, 0, self.f.shape[0] - 1.001), np.clip((b - self.lo[1]) / self.h, 0, self.f.shape[1] - 1.001)
        i, j = g.astype(int), e.astype(int)
        u, w = g - i, e - j
        n, f = self.f.shape[1], self.f.ravel()
        k = i * n + j
        return (f[k] * (1 - w) + f[k + 1] * w) * (1 - u) + (f[k + n] * (1 - w) + f[k + n + 1] * w) * u


def rounded(a: Array, b: Array, r: Array | float) -> Array:
    """What lies in both, their common edge rounded off by a true radius."""
    return np.minimum(np.maximum(a, b), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


@dataclass
class Form:
    """What makes the shape of one car. Heights and lengths in metres, y up, z toward the nose."""

    half: float
    wide: float
    """Half the width at the widest."""
    low: Line
    """Corners (z, y, radius) of what is under the windows, seen from the side."""
    cabin: Line
    section: Line
    """How far the flank is set in at a height: (y, by, how softly it bends there)."""
    side: Line
    """Half the width of the cabin at a height, the same way."""
    tilt: float = 0.0
    """How much the flank's lines rise toward the tail, metres a metre."""
    bow: tuple[float, float] = (0.05, 0.04)
    """How far the corners stand back from the middle of nose and tail."""
    lead: tuple[float, float] = (0.10, 0.05)
    """The same for windscreen and rear window."""
    plan: Line = ((0, 0), (1.4, 0.0, 0.5), (2.4, 0.03))
    """How far the flanks draw in, by the distance from the middle."""
    waist: Line = ((-3, 0), (0, 0, 0.5), (3, 0))
    """How far the cabin's sides draw in, by z."""
    edge: float = 0.028
    """Radius of the shoulder; at the corners of nose and tail it is `end`."""
    end: float = 0.06
    eaves: float = 0.05
    """Radius between roof and sides, and at the pillars beside the windscreen."""
    crown: float = 0.022
    """How much bonnet, roof and boot fall away to their sides."""
    dome: tuple[float, float, float, float] | None = None
    """Raised middle of the bonnet: half width at its front, at the windscreen, height, how softly its edge bends."""
    cowl: float = 1.1
    proud: tuple[float, float, float, float] | None = None
    """A bumper of one piece with the body: from, to, how far it stands out, how far along the flank it reaches."""
    flare: float = 0.006
    axles: tuple[float, float] = (1.5, -1.3)
    arch: float = 0.375


class Shell:
    """The body as distances, and places on it found by rays."""

    def __init__(self, f: Form, wheel: float) -> None:
        self.f, self.wheel, self.half, self.wide = f, wheel, f.half, f.wide
        self.exact = Outline(f.low), Outline(f.cabin)
        box = (-f.half - 0.8, 0.0), (f.half + 0.8, max(p[1] for p in f.cabin) + 0.4)
        self.quick = tuple(Table(q, *box) for q in self.exact)
        self.sides, self.above = self.exact
        self.section, self.lean, self.plan, self.waist = Bends(f.section), Bends(f.side), Bends(f.plan), Bends(f.waist)
        z = [p[0] for p in f.cabin]
        self.mid, self.fore, self.aft = (max(z) + min(z)) / 2, max(z), min(z)
        self.roof = max(p[1] for p in f.cabin)

    def width(self, y: Array, z: Array) -> Array:
        f = self.f
        w = f.wide - self.section(y + f.tilt * z) - np.maximum(self.plan(np.abs(z)), 0)
        for az in f.axles:
            w = w + f.flare * np.exp(-(((np.hypot(np.maximum(y - self.wheel, 0), z - az) - f.arch) / 0.05) ** 2)) * ease(0.24, 0.12, y - self.wheel - f.arch)
        return w

    def low(self, p: Array) -> Array:
        f = self.f
        x, y, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
        u = x / f.wide
        t = np.clip(np.abs(z) / f.half, 0, 1.2) ** 2
        zz = z + np.where(z > 0, f.bow[0], -f.bow[1]) * u**2.4 * t
        yy = y + f.crown * u**2.2 * ease(0.45, 0.8, y)
        if f.dome:
            a, b, high, soft_ = f.dome
            s = np.clip((f.half - z) / (f.half - f.cowl), 0, 1)
            yy = yy - high * ease(a + (b - a) * s + soft_, a + (b - a) * s, x) * ease(f.cowl - 0.02, f.cowl + 0.25, z) * ease(f.half - 0.02, f.half - 0.16, z)
        r = f.edge + (f.end - f.edge) * ease(f.half - 0.30, f.half - 0.04, np.abs(zz))
        d = rounded(self.sides(zz, yy), x - self.width(y, z), r)
        if f.proud:
            a, b, out, reach = f.proud
            d = d - out * ease(a - 0.03, a + 0.01, y) * ease(b + 0.006, b - 0.004, y) * ease(f.half - reach - 0.05, f.half - reach + 0.05, np.abs(z))
        return d

    def cab(self, p: Array) -> Array:
        f = self.f
        x, y, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
        u = x / max(f.side[0][1], 0.1)
        t = np.where(z > self.mid, (z - self.mid) / (self.fore - self.mid), (z - self.mid) / (self.aft - self.mid))
        zz = z + np.where(z > self.mid, f.lead[0], -f.lead[1]) * u**2 * np.clip(t, 0, 1.2) ** 2
        yy = y + f.crown * 1.1 * u**2.2 * ease(self.roof - 0.35, self.roof - 0.1, y)
        return rounded(self.above(zz, yy), x - self.lean(y) + np.maximum(self.waist(z), 0), f.eaves)

    def at(self, p: Array) -> Array:
        return np.minimum(self.low(p), self.cab(p))

    def normal(self, p: Array, fn: Fn | None = None, step: float = 0.002) -> Array:
        fn, p = fn or self.at, np.asarray(p, float)
        g = np.stack([fn(p + d) - fn(p - d) for d in np.eye(3) * step], -1)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)

    out = normal

    def trace(self, o: Array, d: Array, reach: float = 3.0, fn: Fn | None = None) -> Array:
        """Where rays from outside meet the metal."""
        fn = fn or self.at
        o, d = np.broadcast_arrays(np.asarray(o, float), np.asarray(d, float))
        shape = o.shape[:-1]
        o, d = o.reshape(-1, 3), d.reshape(-1, 3)
        t = np.zeros(len(o))
        for table, times, near in ((True, 60, 4e-4), (False, 24, 2e-6)):
            self.sides, self.above = self.quick if table else self.exact
            on = np.flatnonzero(t < reach)
            for _ in range(times):
                if not len(on):
                    break
                f = fn(o[on] + t[on, None] * d[on])
                t[on] = np.minimum(t[on] + f * 0.9, reach)
                on = on[(np.abs(f) > near) & (t[on] < reach)]
        o, d, t = o.reshape(*shape, 3), d.reshape(*shape, 3), t.reshape(shape)
        return o + t[..., None] * d

    # --- As car_parts.Body has it, so that seals and mirrors can stand on this too: seen straight from the side (z, y), from ahead or behind (x, y).
    def flank(self, q: Array, sink: float = 0.0, fn: Fn | None = None) -> Array:
        q = np.asarray(q, float)
        p = self.trace(np.stack([np.full(q.shape[:-1], self.wide + 0.12), q[..., 1], q[..., 0]], -1), np.array([-1.0, 0, 0]), 1.6, fn)
        return p - self.normal(p, fn) * sink if sink else p

    def end(self, q: Array, sign: int, sink: float = 0.0, fn: Fn | None = None) -> Array:
        q = np.asarray(q, float)
        p = self.trace(np.stack([q[..., 0], q[..., 1], np.full(q.shape[:-1], sign * (self.half + 0.12))], -1), np.array([0.0, 0, -sign]), 4.5, fn)
        return p - self.normal(p, fn) * sink if sink else p

    def march(self, o: Array, d: Array, reach: float, step: float = 0.0) -> Array:
        return self.trace(o, d, reach)

    def grid(self, h: float = 0.018) -> tuple[Array, Array]:
        """Distances on a grid, for what is content with that: snow, the lining of the cabin."""
        lo = np.array([-self.wide - 0.09, 0.1, -self.half - 0.12])
        n = np.ceil((np.array([self.wide + 0.09, self.roof + 0.1, self.half + 0.12]) - lo) / h).astype(int) + 1
        x = lo[0] + np.arange(n[0]) * h
        some = np.unique(np.abs(np.round(x, 6)))
        y, z = lo[1] + np.arange(n[1]) * h, lo[2] + np.arange(n[2]) * h
        out = np.empty((len(some), n[1], n[2]), np.float32)
        self.sides, self.above = self.quick
        for i, v in enumerate(some):
            out[i] = self.at(np.stack([np.full((n[1], n[2]), v), *np.meshgrid(y, z, indexing="ij")], -1))
        self.sides, self.above = self.exact
        return out[np.searchsorted(some, np.abs(np.round(x, 6)))], lo


# --- Charts
class Wall:
    """A wall unrolled: U runs in metres from the middle of the nose round one corner, down the flank, round the other to the middle of the tail."""

    def __init__(self, shell: Shell, cab: bool, r: float, ref: float) -> None:
        f = shell.f
        self.shell, self.fn, self.cab, self.r = shell, shell.cab if cab else shell.low, cab, r
        if cab:
            self.ys = np.linspace(min(p[1] for p in f.cabin) + 0.02, shell.roof - 0.006, 60)
            self.xs = shell.lean(self.ys) - r
        else:
            self.ys, self.xs = np.array([0.0, 2.0]), np.full(2, f.wide - self.shell.plan(np.array(f.half - 0.4)) - r)
        x = self.xs
        y = self.ys if cab else np.full(2, ref)
        at = lambda s: shell.trace(np.stack([x, y, np.full(len(y), s * (f.half + 0.3))], -1), np.array([0.0, 0, -s]), 6, self.fn)[:, 2]
        self.zf, self.zb = at(1) - r, at(-1) + r
        on = lambda v: float(np.interp(ref, self.ys, v))
        self.a, self.arc, self.long = on(self.xs), r * np.pi / 2, on(self.zf) - on(self.zb)
        self.total = 2 * self.a + 2 * self.arc + self.long
        self.fore, self.aft = self.a + self.arc, self.a + self.arc + self.long

    def ray(self, u: Array, y: Array) -> tuple[Array, Array]:
        x, zf, zb = (np.interp(y, self.ys, v) for v in (self.xs, self.zf, self.zb))
        back = u > (self.fore + self.aft) / 2
        v = np.where(back, self.total - u, u)
        zc, s = np.where(back, zb, zf), np.where(back, -1.0, 1.0)
        t = np.clip((v - self.a) / self.arc, 0, 1) * np.pi / 2
        o = np.stack([np.where(v < self.a, v / self.a * x, x), y, np.where(v > self.fore, zf + (u - self.fore) / self.long * (zb - zf), zc)], -1)
        d = np.stack([np.sin(t), np.zeros_like(t), s * np.cos(t)], -1)
        return o + d * (self.r + 0.5), -d

    def at(self, q: Array) -> Array:
        q = np.asarray(q, float)
        o, d = self.ray(q[..., 0], q[..., 1])
        return self.shell.trace(o, d, 2.2, self.fn)

    def side(self, q: Array) -> Array:
        """From (z, y) as seen from the side."""
        z, y = np.moveaxis(np.asarray(q, float), -1, 0)
        zf, zb = np.interp(y, self.ys, self.zf), np.interp(y, self.ys, self.zb)
        t = (z - zf) / (zb - zf)
        return np.stack([self.fore + np.clip(t, -0.2, 1.2) * self.long, y], -1)

    def ends(self, q: Array, sign: int) -> Array:
        """From (x, y) as seen from ahead or behind."""
        x, y = np.moveaxis(np.asarray(q, float), -1, 0)
        u = np.minimum(np.abs(x) / np.interp(y, self.ys, self.xs), 1.0 + 1e9 * (sign == 0)) * self.a * np.sign(x)
        return np.stack([u if sign > 0 else self.total - u, y], -1)

    def turn(self, q: Array, sign: int) -> Array:
        """From (s, y), s metres along the metal from the middle of nose or tail and on round the corner."""
        s, y = np.moveaxis(np.asarray(q, float), -1, 0)
        return np.stack([s if sign > 0 else self.total - s, y], -1)


class Top:
    """Seen from above: (x, z)."""

    def __init__(self, shell: Shell, cab: bool) -> None:
        self.shell, self.fn, self.high = shell, shell.cab if cab else shell.low, shell.roof + 0.25

    def at(self, q: Array) -> Array:
        q = np.asarray(q, float)
        return self.shell.trace(np.stack([q[..., 0], np.full(q.shape[:-1], self.high), q[..., 1]], -1), np.array([0.0, -1, 0]), self.high, self.fn)


# --- Laying faces between lines
def offset(p: Array, by: float, closed: bool) -> Array:
    """A line moved to its left."""
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    a, b = (np.roll(n, 1, 0), n) if closed else (np.vstack([n[:1], n]), np.vstack([n, n[-1:]]))
    m = a + b
    return p + m / np.maximum(1 + np.sum(a * b, 1, keepdims=True), 0.35) * by


def holds(poly: Array, q: Array) -> Array:
    """Which places lie within a closed line."""
    hit = np.zeros(len(q), bool)
    for u, v in zip(poly, np.roll(poly, -1, 0), strict=True):
        hit ^= ((u[1] > q[:, 1]) != (v[1] > q[:, 1])) & (q[:, 0] < (v[0] - u[0]) * (q[:, 1] - u[1]) / (v[1] - u[1] if abs(v[1] - u[1]) > 1e-12 else 1e-12) + u[0])
    return hit


def gone(line: Array, q: Array, closed: bool = True) -> Array:
    """How far places are from a line."""
    best = np.full(len(q), 1e9)
    for u, v in itertools.pairwise(np.vstack([line, line[:1]]) if closed else line):
        d = v - u
        t = np.clip((q - u) @ d / max(d @ d, 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(q - u - t[:, None] * d, axis=1))
    return best


@dataclass
class Paint:
    """Another colour or stuff within an outline on a chart."""

    line: Array
    mat: str
    rgb: Sequence[float]
    tag: str = ""


@dataclass
class Panel:
    """One chart with the lines its faces keep to."""

    chart: Wall | Top
    edge: Array
    """The closed line round all of it."""
    rows: list[Array] = field(default_factory=list)
    dots: list[Array] = field(default_factory=list)
    holes: list[Array] = field(default_factory=list)
    gaps: list[tuple[Array, bool]] = field(default_factory=list)
    paints: list[Paint] = field(default_factory=list)

    def tile(self, slit: float) -> tuple[Array, Array]:
        """Corners on the chart and triangles."""
        lines = [(self.edge, True), *((r, False) for r in self.rows), *((h, True) for h in self.holes), *((p.line, True) for p in self.paints)]
        slits = [self.slit(g, closed, slit) for g, closed in self.gaps] if slit else []
        lines += [(p, True) for s in slits for p in s]
        dots = np.vstack([d.reshape(-1, 2) for d in self.dots]) if self.dots else np.zeros((0, 2))
        near = np.full(len(dots), 1e9)
        for line, closed in lines:
            near = np.minimum(near, gone(line, dots, closed))
        dots = dots[(near > 0.022) & holds(self.edge, dots)]
        verts, edges = [], []
        for line, closed in lines:
            k = len(verts)
            verts += line.tolist()
            edges += [(k + i, k + i + 1) for i in range(len(line) - 1)] + ([(k + len(line) - 1, k)] if closed else [])
        verts += dots.tolist()
        v, _, f, *_ = delaunay_2d_cdt([Vector(p) for p in verts], edges, [], 0, 1e-5)
        v, f = np.array([tuple(p) for p in v], float), np.array([t for t in f if len(t) == 3], int)
        mid = v[f].mean(1)
        keep = holds(self.edge, mid)
        for h in self.holes:
            keep &= ~holds(h, mid)
        for s in slits:
            keep &= ~(holds(s[0], mid) if len(s) == 1 else holds(s[0], mid) != holds(s[1], mid))
        a = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
        turn = a[0][:, 0] * a[1][:, 1] - a[0][:, 1] * a[1][:, 0]
        f = np.where(turn[:, None] < 0, f[:, ::-1], f)
        return v, f[keep & (np.abs(turn) > 1e-9)]

    @staticmethod
    def slit(g: Array, closed: bool, half: float) -> list[Array]:
        a, b = offset(g, half, closed), offset(g, -half, closed)
        return [a, b] if closed else [np.vstack([a, b[::-1]])]

    def painted(self, mid: Array) -> Array:
        which = np.full(len(mid), -1)
        for i, p in enumerate(self.paints):
            which[holds(p.line, mid)] = i
        return which


Wash = Callable[[Array, Array, Array, list[str]], Array]


def lay(m: Fine, panel: Panel, mat: str, rgb: Sequence[float], slit: float, wash: Wash | None, deep: float = 0.015, dull: Callable[[Array], Array] | None = None) -> None:
    """A panel's faces into the mesh, on both sides of the car, and the sides and floor of each shut line: a narrow step into the dark.
    dull: negative where dirt lies so thick that paint has lost its gloss."""
    c = panel.chart
    if slit:
        panel.gaps = [(follow(c, g, closed), closed) for g, closed in panel.gaps]
    q, f = panel.tile(slit)
    keep, f = np.unique(f, return_inverse=True)
    q, f = q[keep], f.reshape(-1, 3)
    p = c.at(q)
    n = c.shell.normal(p, c.fn)
    # Counterclockwise from outside, whichever way the chart runs.
    a = p[f]
    face = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    flip = (face * n[f].mean(1)).sum(1) < 0
    f[flip] = f[flip][:, ::-1]
    f = f[np.linalg.norm(face, axis=1) > 1e-9]
    which = panel.painted(q[f].mean(1))
    names = np.array([mat, *(x.mat for x in panel.paints)])[which + 1]
    colour = np.array([tuple(rgb)[:3], *(tuple(x.rgb)[:3] for x in panel.paints)], float)[which + 1]
    tint = np.concatenate([np.repeat(colour[:, None], 3, 1), np.zeros((len(f), 3, 1))], -1)
    tags = np.array(["", *(x.tag for x in panel.paints)])[which + 1]
    if dull is not None:  # Both are the same grey, so nothing shows where one ends but the shine.
        names = np.where((names == "car") & (dull(p[f].mean(1)) < 0), "paint", names)
    if wash is not None:
        tint[..., :3] = np.clip(wash(p[f].reshape(-1, 3), n[f].reshape(-1, 3), tint[..., :3].reshape(-1, 3), np.repeat(tags, 3).tolist()), 0, 1).reshape(-1, 3, 3)
    for s in (1, -1):
        w = np.array([s, 1, 1])
        old = len(m.uvs)
        m.triangles_of(blender(p * w), f[:, ::s], names.tolist(), tint[:, ::s], blender(n * w))
        for i in np.flatnonzero(tags == "wood"):  # Its grain runs along the car.
            m.uvs[old + i] = m.uvs[old + i][:, ::-1]
    if not slit:
        return
    for g, closed in panel.gaps:
        for s in (1, -1):
            groove(m, c, g, closed, slit, deep, s, mat, rgb, wash)


def follow(c: Wall | Top, g: Array, closed: bool, sag: float = 0.0045) -> Array:
    """More points on a line wherever the metal bulges away from the chord between two of them."""
    for _ in range(4):
        p = c.at(g)
        a, b = (g, np.roll(g, -1, 0)) if closed else (g[:-1], g[1:])
        pa, pb = (p, np.roll(p, -1, 0)) if closed else (p[:-1], p[1:])
        far = np.linalg.norm(c.at((a + b) / 2) - (pa + pb) / 2, axis=1) > sag
        if not far.any():
            break
        g = np.insert(g, np.flatnonzero(far) + 1, ((a + b) / 2)[far], 0)
    return g


def groove(m: Fine, c: Wall | Top, g: Array, closed: bool, half: float, deep: float, side: int, mat: str, rgb: Sequence[float], wash: Wash | None) -> None:
    # Its edges lie a hair under the metal's.
    mid = c.at(g)
    n = c.shell.normal(mid, c.fn)
    # Rolled over at one edge, then straight down: the roll catches light, the rest is dark. A tape shows a line only if it is a centimetre wide.
    a, b = (c.at(offset(g, s * (half + 0.0032), closed)) - n * 0.0010 for s in (1, -1))  # Well under it: a straight piece of one need not meet a straight piece of the other.
    a1 = c.at(offset(g, half - 0.0026, closed)) - n * 0.0026
    k = len(g)
    col = np.tile(np.array(tuple(rgb)[:3], float), (k, 1))
    if wash is not None:
        col = np.clip(wash(mid, n, col, [""] * k), 0, 1)
    edge = np.clip(col * 1.35 + 0.03, 0, 1)
    parts = [(mat, np.array([a, a1]), [edge, col * 0.8]), ("rubber", np.array([a1, mid - n * deep, b]), [col * 0 + 0.16, col * 0 + 0.05, col * 0 + 0.16])]
    w = np.array([side, 1, 1])
    for stuff, rows, tones in parts:
        step(m, rows, np.concatenate([np.array(tones), np.zeros((len(rows), k, 1))], -1), n, w, closed, stuff)


def step(m: Fine, rows: Array, t: Array, n: Array, w: Array, closed: bool, mat: str) -> None:
    k = rows.shape[1]
    i, j = np.meshgrid(np.arange(len(rows) - 1), np.arange(k if closed else k - 1), indexing="ij")
    nxt = (j + 1) % k
    f = np.stack([i * k + j, i * k + nxt, (i + 1) * k + nxt, (i + 1) * k + j], -1).reshape(-1, 4)
    v = (rows * w).reshape(-1, 3)
    out = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 0]])
    # The sides of the step look at the metal's normal from below: turned so that they are seen from outside.
    way = np.tile(n * w, (len(rows), 1))[f].mean(1)
    f = np.where((np.sum(out * way, 1) < 0)[:, None], f[:, ::-1], f)
    m.add(blender(v), f.tolist(), mat, t.reshape(-1, 4), smooth=True)


def runs(line: Array, inside: Fn, closed: bool, more: float = 0.004) -> list[tuple[Array, bool]]:
    """The pieces of a line where `inside` is negative, ended exactly where it turns, and `more` beyond."""
    p = np.vstack([line, line[:1]]) if closed else line
    s = inside(p)
    if (s < 0).all():
        return [(line, closed)]
    out: list[list[Array]] = []
    now: list[Array] = []

    def cross(i: int) -> Array:
        a, b = p[i], p[i + 1]
        lo, hi = 0.0, 1.0
        first = s[i] < 0
        for _ in range(24):
            t = (lo + hi) / 2
            if (inside((a + (b - a) * t)[None])[0] < 0) == first:
                lo = t
            else:
                hi = t
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        return a + (b - a) * lo + d * (more if first else -more)
    for i in range(len(p) - 1):
        if s[i] < 0:
            now.append(p[i])
        if (s[i] < 0) != (s[i + 1] < 0):
            now.append(cross(i))
            if s[i] < 0:
                out.append(now)
                now = []
    if s[-1] < 0:
        now.append(p[-1])
    if now:
        # Round the beginning of a closed line two pieces are one.
        if closed and s[0] < 0 and out:
            out[0] = now[:-1] + out[0]
        else:
            out.append(now)
    clean = []
    for r in out:
        q = np.array(r)
        q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 2e-3]]
        if len(q) > 1:
            clean.append((q, False))
    return clean


# --- One whole body
class Plates:
    """The four panels of a car with its lines on them. Outlines: from the side (z, y), from the ends (x, y), round the corners (s, y), from above (x, z)."""

    def __init__(self, shell: Shell, far: bool, stations: float = 0.36) -> None:
        self.shell, self.far = shell, far
        f = shell.f
        step = stations * (2.1 if far else 1)
        self.wall, self.top = Wall(shell, False, max(f.end * 1.6, f.bow[0] * 0.8, 0.12), 0.55), Top(shell, False)
        belt = f.side[0][0]
        self.high, self.roof = Wall(shell, True, f.eaves * 1.25, belt + 0.12), Top(shell, True)
        w, h = self.wall, self.high

        def columns(c: Wall) -> Array:
            k = (2 if far else 4) if c is w else (2 if far else 3)
            n = lambda long, s: max(1, round(long / s))
            front = np.linspace(0, c.a, n(c.a, step * (0.95 if far else 0.62)) + 1)
            flank = np.linspace(c.fore, c.aft, n(c.long, step) + 1)
            arc = np.linspace(c.a, c.fore, k + 1)
            return np.concatenate([front, arc[1:-1], flank, c.total - arc[1:-1][::-1], c.total - front[::-1]])
        # --- Under the windows
        u = self.u = columns(w)
        self.hem = self.sill(w, u)
        self.bottom = float(self.hem.min())
        y = np.arange(max(f.proud[1] + 0.02 if f.proud else 0.0, 0.52), shell.roof, 0.012)
        self.brow = self.rim(w, u, y)
        self.brow_at = lambda uu: np.interp(uu, u, self.brow)
        self.loop = w.at(np.stack([u, self.brow], -1))
        # --- Above them: from where the glass house stands on the metal to the edge of its roof.
        v = self.v = columns(h)
        foot = np.full(len(v), belt)
        for _ in range(7):
            p = h.at(np.stack([v, foot], -1))
            foot = np.clip(self.top.at(p[:, [0, 2]])[:, 1], h.ys[0], shell.roof - 0.2)
        self.foot = foot
        self.eave = self.rim(h, v, np.arange(shell.roof - 0.26, shell.roof + 0.01, 0.006))
        self.loft = h.at(np.stack([v, self.eave], -1))
        base = h.at(np.stack([v, foot], -1))
        self.base = base
        _, d = h.ray(v, foot)
        within = base + d * 0.03
        r = lambda uu: f.edge + (f.end - f.edge) * np.clip(1 - np.minimum(uu, w.total - uu) / (w.a + w.arc * 1.6), 0, 1)
        # Down the middle it has corners too, or it would run straight from end to end.
        shut = lambda line: np.vstack([line, np.stack([np.zeros(n := max(3, round(np.ptp(line[:, 1]) / step))), np.linspace(line[-1, 1], line[0, 1], n + 2)[1:-1]], -1)])
        self.under = Panel(w, np.vstack([np.stack([u, self.brow], -1), np.stack([u, self.hem], -1)[::-1]]))
        self.over = Panel(self.top, shut(self.loop[:, [0, 2]]), holes=[within[:, [0, 2]]])
        self.house = Panel(h, np.vstack([np.stack([v, self.eave], -1), np.stack([v, foot - 0.012], -1)[::-1]]))
        self.lid = Panel(self.roof, shut(self.loft[:, [0, 2]]))
        # --- Rows that hold a curve in place
        for part in (0.62,) if far else (0.9, 0.42):
            self.under.rows.append(np.stack([u, self.brow - part * r(u)], -1))
            if part < 1:
                self.over.rows.append(self.inward(self.loop, part * r(u)))
        for part in (0.7,) if far else (0.75,):
            self.house.rows.append(np.stack([v, self.eave - part * f.eaves * 0.75], -1))
            self.lid.rows.append(self.inward(self.loft, np.full(len(v), part * f.eaves * 0.8)))
        for k in np.linspace(0, 1, 3)[1:-1]:
            self.house.rows.append(np.stack([v, foot * (1 - k) + self.eave * k], -1))
        # Few in the middle of roof, bonnet and boot: the snow lies on them.
        x = np.linspace(0, f.wide, 3 if far else 5)
        zs = np.linspace(-f.half, f.half, round(2 * f.half / (step * 1.25)))
        gx, gz = np.meshgrid(x, zs)
        for panel in (self.over, self.lid):
            panel.dots.append(np.stack([gx.ravel(), gz.ravel()], -1))

    def rim(self, c: Wall, u: Array, y: Array) -> Array:
        """Where a wall has turned half way into the top above it."""
        gu, gy = np.meshgrid(u, y, indexing="ij")
        up = c.shell.normal(c.at(np.stack([gu, gy], -1)), c.fn)[..., 1]
        want = np.clip((1 + np.clip(up[:, 0], 0, 1)) / 2, 0.6, 0.985)
        k = np.where((up > want[:, None]).any(1), (up > want[:, None]).argmax(1), len(y) - 1)
        lo, hi = y[np.maximum(k - 1, 0)], y[k]
        for _ in range(14):
            mid = (lo + hi) / 2
            over = c.shell.normal(c.at(np.stack([u, mid], -1)), c.fn)[:, 1] > want
            lo, hi = np.where(over, lo, mid), np.where(over, mid, hi)
        return (lo + hi) / 2

    def sill(self, c: Wall, u: Array) -> Array:
        """Where a wall has turned under."""
        y = np.arange(0.6, 0.12, -0.012)
        gu, gy = np.meshgrid(u, y, indexing="ij")
        p = c.at(np.stack([gu, gy], -1))
        under = (c.shell.normal(p, c.fn)[..., 1] < -0.62) | (np.abs(c.fn(p)) > 1e-3)
        return y[np.maximum(np.where(under.any(1), under.argmax(1), len(y)) - 1, 0)]

    def inward(self, loop: Array, by: Array) -> Array:
        """A loop drawn in, seen from above."""
        p = loop[:, [0, 2]]
        d = np.gradient(p, axis=0)
        n = np.stack([d[:, 1], -d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        mid = np.array([0.0, p[:, 1].mean()])
        n *= np.where(((mid - p) * n).sum(1) < 0, -1, 1)[:, None]
        q = p + n * by[:, None]
        q[:, 0] = np.where(q[:, 0] < 0.002, 0.0, q[:, 0])
        return q

    # --- What is drawn on it
    def level(self, heights: Sequence[float], tilt: float | None = None, wall: str = "under") -> None:
        """Rows along the flank at these heights (at z 0), rising as the flank's own lines do."""
        f = self.shell.f
        t = f.tilt if tilt is None else tilt
        z = self.loop[:, 2]
        for y in heights:
            row = np.stack([self.u, y - t * z], -1)
            ok = (row[:, 1] < self.brow - 0.018) & (row[:, 1] > self.hem + 0.012)
            for part in np.split(np.arange(len(row)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if ok[part[0]] and len(part) > 1:
                    self.under.rows.append(row[part])

    def below(self, q: Array) -> Array:
        """From the side: negative on the lower wall."""
        return q[:, 1] - self.brow_at(self.wall.side(q)[:, 0])

    def above(self, q: Array) -> Array:
        u = self.high.side(q)[:, 0]
        return np.maximum(np.interp(u, self.v, self.foot) - q[:, 1], q[:, 1] - np.interp(u, self.v, self.eave))

    def shut(self, corners: Line, closed: bool = True, step: float = 0.8) -> None:
        """A shut line seen from the side: down the flank, over the shoulder and up beside the windows."""
        line = curved(corners, step, 2, closed)
        for q, c in runs(line, self.below, closed):
            self.under.gaps.append((self.wall.side(q), c))
        for q, c in runs(line, self.above, closed):
            self.house.gaps.append((self.high.side(q), c))
        for a, b in itertools.pairwise(np.vstack([line, line[:1]]) if closed else line):
            t = np.linspace(0, 1, 60)[:, None]
            q = a * (1 - t) + b * t
            on = (self.below(q) > 0) & (q[:, 1] < np.interp(self.high.side(q)[:, 0], self.v, self.foot))
            if on.any():
                z = float(q[on, 0].mean())
                i = np.argsort(self.loop[:, 2])
                k = np.argsort(self.base[:, 2])
                x1, x0 = np.interp(z, self.loop[i, 2], self.loop[i, 0]), np.interp(z, self.base[k, 2], self.base[k, 0])
                if x1 - x0 > 0.004:
                    self.over.gaps.append((np.array([(x0 - 0.01, z), (x1 + 0.004, z)]), False))

    def shut_top(self, corners: Line, closed: bool = False) -> None:
        """From above: bonnet, boot."""
        self.over.gaps.append((curved(corners, 0.6, 2, closed), closed))

    def shut_end(self, corners: Line, sign: int, closed: bool = False, house: bool = False) -> None:
        c = self.high if house else self.wall
        self.within(c, c.ends(curved(corners, 0.6, 2, closed), sign), closed)

    def within(self, c: Wall, line: Array, closed: bool) -> None:
        """Only what of a line lies on the wall and not above or below it."""
        if c is self.wall:
            own, on = self.under, lambda q: q[:, 1] - self.brow_at(q[:, 0])
        else:
            own, on = self.house, lambda q: np.maximum(np.interp(q[:, 0], self.v, self.foot) - q[:, 1], q[:, 1] - np.interp(q[:, 0], self.v, self.eave))
        own.gaps += runs(line, on, closed)

    def shut_turn(self, corners: Line, sign: int, closed: bool = False) -> None:
        """Round nose or tail, by metres along the metal."""
        self.within(self.wall, self.wall.turn(curved(corners, 0.16, 4, closed), sign), closed)

    def window(self, line: Array) -> None:
        self.house.holes.append(self.high.side(line))

    def screen(self, line: Array, sign: int) -> None:
        """line: whole, both halves."""
        half = line[line[:, 0] > 1e-6]
        i = int(np.argmin(np.where(half[:, 1] < line[:, 1].mean(), half[:, 0], 9)))
        half = np.roll(half, -i, 0)
        if half[-1, 1] < line[:, 1].mean():
            half = half[::-1]
        half = np.vstack([[(-0.02, half[0, 1])], half, [(-0.02, half[-1, 1])]])
        self.house.holes.append(self.high.ends(half, sign))

    def lamp(self, line: Array, sign: int) -> None:
        if line[:, 0].min() < 1e-3:
            line = np.where(line[:, :1] < 1e-3, np.array([-0.02, 0]), 0) + line
        self.under.holes.append(self.wall.turn(line, sign))

    def arch(self, z: float, r: float) -> Array:
        """The wheel's opening, from the side, from one foot over to the other."""
        t = np.linspace(0, np.pi, 7 if self.far else 19)
        y = self.shell.wheel
        return np.vstack([[(z + r, self.bottom)], np.stack([z + r * np.cos(t), y + r * np.sin(t)], -1), [(z - r, self.bottom)]])

    def arches(self, r: float) -> None:
        for az in self.shell.f.axles:
            q = self.arch(az, r)
            q[[0, -1], 1] -= 0.06
            self.under.holes.append(self.wall.side(q))

    def paint(self, line: Array, mat: str, rgb: Sequence[float], tag: str = "", where: str = "under") -> None:
        """line: on the chart itself."""
        getattr(self, where).paints.append(Paint(np.asarray(line, float), mat, rgb, tag))

    def belt(self, y: float | Fn, mat: str, rgb: Sequence[float], tag: str = "") -> None:
        """Everything on the lower wall beneath a height."""
        u = self.u
        top = np.full(len(u), y) if np.isscalar(y) else y(self.loop[:, 2])
        self.paint(np.vstack([np.stack([u, top], -1), [(self.wall.total + 0.05, top[-1]), (self.wall.total + 0.05, 0.0), (-0.05, 0.0), (-0.05, top[0])]]), mat, rgb, tag)

    def emit(self, m: Fine, mat: str, rgb: Sequence[float], wash: Wash | None, slit: float = 0.0062, roof: tuple[str, Sequence[float]] | None = None, dull: Callable[[Array], Array] | None = None) -> None:
        for panel in (self.under, self.over, self.house, self.lid):
            a, b = roof if roof and panel in (self.house, self.lid) else (mat, rgb)
            lay(m, panel, a, b, 0.0 if self.far else slit, wash, dull=dull if panel is self.under else None)
        # Its floor, black.
        q = self.wall.at(np.stack([self.u, self.hem], -1))
        ring = np.vstack([q, (q * (-1, 1, 1))[::-1]])
        ring = ring[np.r_[True, np.linalg.norm(np.diff(ring, axis=0), axis=1) > 1e-4]]
        k = len(q)
        f = [(i, i + 1, len(ring) - 2 - i, len(ring) - 1 - i) for i in range(min(k, len(ring) // 2) - 1)]
        up = [g if np.cross(ring[g[1]] - ring[g[0]], ring[g[2]] - ring[g[0]])[1] < 0 else g[::-1] for g in f]
        m.add(blender(ring), up, "rubber", (0.2, 0.2, 0.2, 0))
