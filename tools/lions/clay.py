"""Sculpting with distance fields on a grid: add or carve soft shapes, then mesh the surface. numpy only."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Array = np.ndarray
Vec = Sequence[float]


def rotation(yaw: float = 0, pitch: float = 0, roll: float = 0) -> Array:
    """Degrees. Yaw turns +z toward +x, pitch tips +z up, roll leans +y toward -x."""
    a, b, c = np.radians([yaw, -pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def smooth(points: Sequence[Vec], n: int) -> Array:
    """Catmull-Rom through the points; columns after the third (radii) are smoothed too."""
    p = np.asarray(points, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for t in np.linspace(0, len(p) - 1, n):
        i = min(int(t), len(p) - 2)
        u = t - i
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u**3))
    return np.array(out)


class Clay:
    def __init__(self, lo: Vec, hi: Vec, h: float) -> None:
        self.lo, self.h = np.asarray(lo, float), h
        self.shape = tuple(int(np.ceil((b - a) / h)) + 1 for a, b in zip(lo, hi))
        self.f = np.full(self.shape, 0.2, np.float32)
        self.stack: list[tuple[Array, Array, float]] = [(np.eye(3), np.zeros(3), 1.0)]

    # Frames: everything is placed in the current one, so a head or a whole cub can be posed as a unit.
    def push(self, at: Vec, turn: Array | None = None, scale: float = 1.0) -> None:
        r, t, s = self.stack[-1]
        self.stack.append((r @ (np.eye(3) if turn is None else turn), t + r @ np.asarray(at, float) * s, s * scale))

    def pop(self) -> None:
        self.stack.pop()

    def world(self, p: Vec) -> Array:
        r, t, s = self.stack[-1]
        return t + r @ np.asarray(p, float) * s

    def _window(self, at: Vec, extent: Array, turn: Array | None, k: float):
        """The grid cells round a shape `extent` wide (half sizes in its own axes), and their coordinates in those axes."""
        r, _, s = self.stack[-1]
        c = self.world(at)
        m = r if turn is None else r @ turn
        pad = np.sqrt((m**2) @ (np.asarray(extent, float) ** 2)) * s + k * s + 2 * self.h
        got = self._cells(c - pad, c + pad)
        if got is None:
            return None
        w, ax = got
        g = [(ax[0] - c[0])[:, None, None] / s, (ax[1] - c[1])[None, :, None] / s, (ax[2] - c[2])[None, None, :] / s]
        g = [v.astype(np.float32) for v in g]
        q = [sum(np.float32(m[n, i]) * g[n] for n in range(3)) for i in range(3)]
        return w, q, s

    def _cells(self, a: Array, b: Array):
        i = np.maximum(0, np.floor((a - self.lo) / self.h).astype(int))
        j = np.minimum(self.shape, np.ceil((b - self.lo) / self.h).astype(int) + 1)
        if np.any(j <= i):
            return None
        return tuple(slice(p, q) for p, q in zip(i, j)), [np.arange(p, q) * self.h + self.lo[n] for n, (p, q) in enumerate(zip(i, j))]

    def _mix(self, w, d: Array, k: float, mode: str) -> None:
        f = self.f[w]
        if mode == "carve":
            d = -d
        if k <= 0:
            self.f[w] = np.minimum(f, d) if mode == "add" else np.maximum(f, d)
            return
        e = np.maximum(k - np.abs(f - d), 0) / k
        self.f[w] = np.minimum(f, d) - e * e * k * 0.25 if mode == "add" else np.maximum(f, d) + e * e * k * 0.25

    def shape_at(self, fn: Callable[[Array, Array, Array], Array], at: Vec, reach: float | Vec, turn: Array | None = None, k: float = 0.02, mode: str = "add") -> None:
        got = self._window(at, np.broadcast_to(reach, 3), turn, k)
        if got:
            w, q, s = got
            self._mix(w, (fn(*q) * s).astype(np.float32), k * s, mode)

    def blob(self, at: Vec, r: Vec, turn: Array | None = None, k: float = 0.02, mode: str = "add", groove: Callable | None = None) -> None:
        r = np.asarray(r, np.float32)

        def fn(x, y, z):
            d = ellipsoid(x, y, z, r)
            return d if groove is None else d + groove(x, y, z)
        self.shape_at(fn, at, r if groove is None else r * 1.15, turn, k, mode)

    def tube(self, points: Sequence[Vec], k: float = 0.015, mode: str = "add", n: int = 0) -> None:
        """A strand through points (x, y, z, radius)."""
        p = smooth(points, n or max(2, (len(points) - 1) * 5 + 1)) if len(points) > 2 else np.asarray(points, float)
        # In world space, one segment at a time: each only touches the cells near it.
        s = self.stack[-1][2]
        q = np.array([self.world(v) for v in p[:, :3]])
        r = p[:, 3] * s
        near = r.max() + k * s + 2 * self.h
        got = self._cells(q.min(0) - near, q.max(0) + near)
        if got is None:
            return
        w, _ = got
        best = np.full([v.stop - v.start for v in w], 1.0, np.float32)
        for a, b, ra, rb in zip(q[:-1], q[1:], r[:-1], r[1:]):
            part = self._cells(np.minimum(a, b) - near, np.maximum(a, b) + near)
            if part is None:
                continue
            v, ax = part
            x, y, z = [(ax[n] - a[n]).astype(np.float32).reshape([-1 if m == n else 1 for m in range(3)]) for n in range(3)]
            d = b - a
            t = np.clip((x * np.float32(d[0]) + y * np.float32(d[1]) + z * np.float32(d[2])) / np.float32(max(float(d @ d), 1e-12)), 0, 1)
            e = np.sqrt((x - t * np.float32(d[0])) ** 2 + (y - t * np.float32(d[1])) ** 2 + (z - t * np.float32(d[2])) ** 2) - (np.float32(ra) + t * np.float32(rb - ra))
            into = tuple(slice(i.start - o.start, i.stop - o.start) for i, o in zip(v, w))
            best[into] = np.minimum(best[into], e)
        self._mix(w, best, k * s, mode)

    def block(self, at: Vec, half: Vec, turn: Array | None = None, round_: float = 0.01, k: float = 0.0, mode: str = "add") -> None:
        b = np.asarray(half, float) - round_

        def fn(x, y, z):
            q = [np.abs(v) - e for v, e in zip((x, y, z), b)]
            out = np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q))
            return out + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - round_
        self.shape_at(fn, at, half, turn, k, mode)

    def skin(self, o: Vec, d: Vec, far: float = 0.5) -> Array:
        """Where a ray from inside first leaves the clay, in the current frame."""
        r, t, s = self.stack[-1]
        d = np.asarray(d, float) / np.linalg.norm(d)
        steps = np.arange(0, far, self.h / s * 0.5)
        p = np.asarray(o, float) + steps[:, None] * d
        g = ((t + p @ r.T * s) - self.lo) / self.h
        i = np.clip(g.astype(int), 0, np.array(self.shape) - 2)
        u = np.clip(g - i, 0, 1)
        f = sum(self.f[tuple((i + c).T)] * np.prod(np.where(c, u, 1 - u), 1) for c in (np.array([a, b, e]) for a in (0, 1) for b in (0, 1) for e in (0, 1)))
        out = np.flatnonzero(f > 0)
        return p[out[0]] if len(out) else p[-1]

    def drape(self, o: Vec | Sequence[Vec], dirs: Sequence[Vec], r: float | Sequence[float], sink: float = 0.0, k: float = 0.01, mode: str = "add") -> None:
        """A strand laid on the surface, found by rays; `sink` sets how deep its middle lies."""
        o = np.broadcast_to(np.asarray(o, float), (len(dirs), 3))
        pts = []
        for a, d, q in zip(o, dirs, np.broadcast_to(r, len(dirs))):
            d = np.asarray(d, float) / np.linalg.norm(d)
            pts.append((*(self.skin(a, d) - d * sink), q))
        self.tube(pts, k, mode, n=(len(pts) - 1) * 4 + 1)

    def axes(self) -> list[Array]:
        x, y, z = [np.arange(n, dtype=np.float32) * self.h + self.lo[i] for i, n in enumerate(self.shape)]
        return [x[:, None, None], y[None, :, None], z[None, None, :]]


def ellipsoid(x: Array, y: Array, z: Array, r: Vec) -> Array:
    a = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
    b = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
    return a * (a - 1) / np.maximum(b, 1e-6)


def noise(shape: tuple[int, ...], cells: float, h: float, rng: np.random.Generator) -> Array:
    """Smooth random field in -1..1 with features `cells` across, by stretching a coarse random grid."""
    out = None
    size = [int(np.ceil(n * h / cells)) + 3 for n in shape]
    out = rng.uniform(-1, 1, size).astype(np.float32)
    for ax, n in enumerate(shape):
        t = np.arange(n) * h / cells
        i = t.astype(int)
        u = (t - i).astype(np.float32)
        u = u * u * (3 - 2 * u)
        s = [1, 1, 1]
        s[ax] = n
        u = u.reshape(s)
        out = np.take(out, i, ax) * (1 - u) + np.take(out, i + 1, ax) * u
    return out


def blur(f: Array, passes: int = 1) -> Array:
    for _ in range(passes):
        for ax in range(3):
            p = np.concatenate([np.take(f, [0], ax), f, np.take(f, [-1], ax)], ax)
            n = f.shape[ax]
            f = 0.25 * np.take(p, range(0, n), ax) + 0.5 * f + 0.25 * np.take(p, range(2, n + 2), ax)
    return f


def settle(f: Array, h: float, depth: Array, shrink: float, gap: float = 0.05, lean: float = 0.65) -> Array:
    """Snow lying on the clay: the solid swept upward by `depth` (a field in world units), then shrunk so it only survives
    on faces that look up. Nothing gathers under an overhang. `lean` is how fast it narrows as it rises, so small things hold little."""
    n = f.shape[1]
    over = np.full_like(f, 1.0)                                     # nearest solid straight above, leaving `gap` free
    lift = int(round(gap / h))
    run = np.minimum.accumulate(f[:, ::-1], axis=1)[:, ::-1]
    over[:, : n - lift] = run[:, lift:]
    deep = depth * np.clip(blur(np.clip(over / (4 * h), -1, 1), 4) * 1.4 - 0.2, 0, 1)
    out = np.full_like(f, 1.0)
    for i in range(int(depth.max() / h) + 2):
        out[:, i:] = np.minimum(out[:, i:], f[:, : n - i] + lean * i * h + np.maximum(i * h - deep[:, i:], 0))
    return blur(out + shrink, 3)


def mesh(f: Array, lo: Array, h: float, least: int = 400) -> tuple[Array, Array]:
    """Surface nets: one vertex per crossed cell, one quad per crossed edge. Loose pieces under `least` corners are dropped."""
    s = f < 0
    n = [d - 1 for d in f.shape]
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    count = sum(s[i:n[0] + i, j:n[1] + j, k:n[2] + k].astype(np.uint8) for i, j, k in corners)
    cell = np.argwhere((count > 0) & (count < 8))
    ident = np.full(n, -1, np.int32)
    ident[tuple(cell.T)] = np.arange(len(cell))
    v = np.stack([f[tuple((cell + c).T)] for c in corners], 1)
    total, hits = np.zeros((len(cell), 3)), np.zeros(len(cell))
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") != 1:
                continue
            cross = (v[:, a] < 0) != (v[:, b] < 0)
            t = np.where(cross, v[:, a] / np.where(cross, v[:, a] - v[:, b], 1), 0)
            p = np.array(corners[a]) + t[:, None] * (np.array(corners[b]) - np.array(corners[a]))
            total += p * cross[:, None]
            hits += cross
    pts = (cell + total / hits[:, None]) * h + lo
    quads = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        lowq, highq = [slice(None)] * 3, [slice(None)] * 3
        lowq[ax], highq[ax] = slice(0, -1), slice(1, None)
        e = np.argwhere(s[tuple(lowq)] != s[tuple(highq)])
        e = e[(e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < n[u]) & (e[:, w] < n[w])]
        inside = s[tuple(e.T)]
        q = []
        for du, dw in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = e.copy()
            c[:, u] -= du
            c[:, w] -= dw
            q.append(ident[tuple(c.T)])
        q = np.stack(q, 1)
        q[~inside] = q[~inside][:, ::-1]
        quads.append(q)
    q = np.vstack(quads)
    # Label connected pieces: join the two ends of every edge, then let each corner point straight at its piece's first.
    a, b = np.concatenate([q[:, 0], q[:, 1], q[:, 2]]), np.concatenate([q[:, 1], q[:, 2], q[:, 3]])
    label = np.arange(len(pts))
    while len(a):
        ra, rb = label[a], label[b]
        apart = ra != rb
        a, b, ra, rb = a[apart], b[apart], ra[apart], rb[apart]
        label[np.maximum(ra, rb)] = np.minimum(ra, rb)
        while not np.array_equal(up := label[label], label):
            label = up
    keep = np.bincount(label, minlength=len(pts))[label] >= least
    index = np.cumsum(keep) - 1
    return pts[keep], index[q[keep[q[:, 0]]]]
