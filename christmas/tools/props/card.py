"""Corrugated card: panels with thickness whose cut edges show their flutes, cartons with flaps that were once taped down, and cartons trodden flat."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

from lying import split
from shape import Array, Fine, Vec, np, plain

Tint = tuple[float, ...]
KRAFT = "#a4835a"
THICK = 0.0045


def dark(t: Tint, by: float) -> Tint:
    return (*(v * by for v in t[:3]), t[3] if len(t) > 3 else 0.0)


def panel(m: Fine, a: Vec, b: Vec, c: Vec, tint: Tint, far: bool = False, inner: Tint | None = None, cut: str = "", wet: Callable[[Array], Array] | None = None, d: Vec | None = None, cells: tuple[int, int] = (1, 1), thick: float = THICK) -> None:
    """One flat piece from corner a along to b and up to c (d: the fourth corner, if it is no parallelogram), its printed side toward b-a x c-a, its thickness behind. cut: which edges show their flutes: b(ottom), t(op), l, r.
    wet(places): what is left of the colour there."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    d = b + c - a if d is None else np.asarray(d, float)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    inner = inner or dark(tint, 0.8)
    nu, nv = (1, 1) if far else cells
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    p = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v
    uv = np.c_[u * np.linalg.norm(b - a), v * np.linalg.norm(c - a)]
    k = nu + 1
    f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(nv) for i in range(nu)]

    def shade(t: Tint, q: Array) -> Array:
        s = np.ones(len(q)) if wet is None else wet(q)
        return np.c_[np.asarray(t[:3]) * s[:, None], np.full(len(q), 0.2)]
    m.add(p, f, "paper", shade(tint, p), uv)
    if far:
        m.add(p, [q[::-1] for q in f], "paper", shade(inner, p), uv)
        return
    back = p - n * thick
    m.add(back, [q[::-1] for q in f], "paper", shade(inner, back), uv)
    for name, x, y in (("b", a, b), ("t", d, c), ("l", c, a), ("r", b, d)):
        long = float(np.linalg.norm(y - x))
        if name in cut:  # Flutes: a light wall, a dark hollow, a finger's nail apart.
            s = np.linspace(0, 1, max(4, 2 * round(long / 0.028)) + 1)[:, None]
            q = x + (y - x) * s
            col = np.where(np.arange(len(s))[:, None] % 2, 0.42, 1.12)
        else:
            q, col = np.array([x, y]), np.full((2, 1), 0.95)
        j = len(q)
        v_ = np.vstack([q, q - n * thick])
        t = np.c_[np.clip(np.asarray(tint[:3]) * np.vstack([col, col]), 0, 1), np.full(2 * j, 0.2)]
        m.add(v_, [(j + i, j + i + 1, i + 1, i) for i in range(j - 1)], "paper", t)


def leaf(m: Fine, p: Array, tint: Tint, inner: Tint | None = None, wet: Callable[[Array], Array] | None = None, thick: float = THICK, cut: str = "tlr", back: Sequence[int] = (), skip: int = 0) -> Array:
    """One bent piece of board: a grid of places (rows, columns, 3), its printed side toward columns x rows, its thickness behind that. cut: edges that show what is between the two papers. back: which rows its rear side has, if not all;
    skip: so many first rows have no rear of their own. Returns its normals."""
    r, k = p.shape[:2]
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    inner = inner or dark(tint, 0.8)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2).mean(1))]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2).mean(0))]
    uv = np.stack(np.meshgrid(along, run), -1)

    def shade(t: Tint, q: Array, much: float | Array = 1.0) -> Array:
        q = q.reshape(-1, 3)
        w = np.ones(len(q)) if wet is None else wet(q)
        return np.c_[np.clip(np.asarray(t[:3]) * (w * much)[:, None], 0, 1), np.full(len(q), 0.2)]
    j, i = np.meshgrid(np.arange(r - 1), np.arange(k - 1), indexing="ij")
    f = np.stack([j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i], -1).reshape(-1, 4)
    m.add(p.reshape(-1, 3), f.tolist(), "paper", shade(tint, p), uv.reshape(-1, 2), smooth=True)
    rows = list(back) or list(range(skip, r))
    q = (p - n * thick)[rows]
    j, i = np.meshgrid(np.arange(len(rows) - 1), np.arange(k - 1), indexing="ij")
    f = np.stack([j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1], -1).reshape(-1, 4)
    m.add(q.reshape(-1, 3), f.tolist(), "paper", shade(inner, q), uv[rows].reshape(-1, 2), smooth=True)
    for name, line in (("t", (rows[-1], slice(None))), ("r", (rows, k - 1)), ("l", (rows, 0))):
        if name not in cut:
            continue
        a = p[line]
        b = a - n[line] * thick
        # Paper, the dark of its flutes, paper; at its sides the dark alone.
        v = np.stack([a, (a + b) / 2, b] if name == "t" else [a, b])
        t = np.concatenate([shade(tint, a, 1.12), shade(tint, a, 0.45), shade(inner, a, 1.12)] if name == "t" else [shade(tint, a, 0.95), shade(inner, a, 0.6)])
        h = len(a)
        turn = 1 if name == "l" else -1
        m.add(v.reshape(-1, 3), [(g * h + e, g * h + e + 1, (g + 1) * h + e + 1, (g + 1) * h + e)[::turn] for g in range(len(v) - 1) for e in range(h - 1)], "paper", t)
    return n


def sprung(edge: Array, out: Vec, up: Vec, long: float, bend: float, curl: float, twist: float = 0.0, taper: float = 0.0, r: float = 0.006, rows: int = 3, fold: int = 3) -> Array:
    """Places for a flap that goes on from an edge (columns, 3): the board rolls over at the crease and springs back along its length. out, up: across the edge and on from its wall; bend: how far it is folded, radians from `up`;
    curl: how much of that it takes back toward its end (below 0: it droops on), twist: how much more so at the one end of the edge than at the other. taper: how much shorter it is at its corners."""
    k = len(edge)
    out, up = np.asarray(out, float), np.asarray(up, float)
    along = edge[-1] - edge[0]
    along = along / np.linalg.norm(along)
    s = np.linspace(-1, 1, k)
    back = curl + twist * s
    first = abs(bend) * r
    turns = [np.full(k, bend / fold)] * fold + [-back / rows * (0.5 if i == 0 else 1.0) for i in range(rows)]
    steps = [first / fold] * fold + [max(long - first, 0.01) / rows] * rows
    got, at, turn = [edge], edge.copy(), np.zeros(k)
    for d, step in zip(turns, steps):
        half = turn + d / 2
        turn = turn + d
        way = np.cos(half)[:, None] * up + np.sin(half)[:, None] * out
        at = at + way * step
        got.append(at)
    # Its corners are soft: they went first.
    got[-1] = got[-1] - way * (min(0.010, 0.05 * long) * np.abs(s) ** 6)[:, None]
    p = np.array(got)
    t = np.linspace(0, 1, len(p)) ** 2
    return p - along * (taper * t[:, None] * s[None])[..., None]


def flap(m: Fine, a: Vec, b: Vec, out: Vec, long: float, tint: Tint, far: bool, curl: float = 0.0, taper: float = 0.0, **how: object) -> None:
    """A flap hinged on the edge from a to b, going toward `out`; curl: how far its end bends on, against its printed side. taper: how much shorter its end is at each corner."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    o = np.asarray(out, float)
    o = o / np.linalg.norm(o)
    along = (b - a) / np.linalg.norm(b - a)
    n = np.cross(along, o)
    if curl and not far:
        half, tip = o * long * 0.55, o * long * 0.55 + (o * np.cos(curl) - n * np.sin(curl)) * long * 0.45
        panel(m, a, b, a + half, tint, far, d=b + half, **how)
        panel(m, a + half, b + half, a + tip + along * taper, tint, far, d=b + tip - along * taper, cut="t", **how)
    else:
        panel(m, a, b, a + o * long + along * taper, tint, far, d=b + o * long - along * taper, cut="t", **how)


def _plain(m: Fine, size: Vec, tint: Tint, open_: bool, flaps: Sequence[float], wet: Callable[[Array], Array] | None, cells: tuple[int, int]) -> None:
    """A carton as it is from afar."""
    w, d, h = size[0] / 2, size[1] / 2, size[2]
    rng = np.random.default_rng(int(1000 * (size[0] + 7 * size[1] + 31 * size[2])))
    foot = [np.array((*p, 0.0)) for p in ((-w, -d), (w, -d), (w, d), (-w, d))]
    lid = [p + (0, 0, h) for p in foot]
    for i in range(4):
        j = (i + 1) % 4
        panel(m, foot[i], foot[j], lid[i], tint, True, d=lid[j], wet=wet, cells=cells if wet is not None else (1, 1))
    if not open_:
        s = 0.0015
        half = [(lid[0] + lid[3]) / 2, (lid[1] + lid[2]) / 2]
        up = np.array((0, 0, s))
        panel(m, lid[0] + up, lid[1] + up, half[0] + up - (0, s, 0), tint, True, d=half[1] + up - (0, s, 0), cut="t", wet=wet)
        panel(m, lid[2] + up, lid[3] + up, half[1] + up + (0, s, 0), tint, True, d=half[0] + up + (0, s, 0), cut="t", wet=wet)
        return
    panel(m, foot[0] + (0, 0, 0.012), foot[1] + (0, 0, 0.012), foot[3] + (0, 0, 0.012), dark(tint, 0.6), True)
    for i, (o, drop, long) in enumerate(zip(((0, -1), (1, 0), (0, 1), (-1, 0)), flaps, (d, w, d, w))):
        flap(m, lid[i], lid[(i + 1) % 4], (o[0], o[1], -drop), min(long, 0.24), tint, True, 0.0, rng.uniform(0, 0.012), wet=wet)


class Box:
    """What a carton is once it stands: how far its front wall has come out at a place, and along which lines that wall is bent. What is printed on it goes by that."""

    def __init__(self, x: Array, z: Array, y: Array) -> None:
        self.x, self.z, self.y = x, z, y

    def front(self, x: Array, z: Array) -> Array:
        """The wall's own place y, exactly as its faces have it."""
        x, z = np.clip(np.asarray(x, float), self.x[0], self.x[-1]), np.clip(np.asarray(z, float), self.z[0], self.z[-1])
        i, j = np.clip(np.searchsorted(self.x, x) - 1, 0, len(self.x) - 2), np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2)
        u, v = (x - self.x[i]) / (self.x[i + 1] - self.x[i]), (z - self.z[j]) / (self.z[j + 1] - self.z[j])
        y = self.y
        return (y[j, i] * (1 - u) + y[j, i + 1] * u) * (1 - v) + (y[j + 1, i] * (1 - u) + y[j + 1, i + 1] * u) * v


def printed(m: Fine, first: int, box: Box | None, deep: float) -> None:
    """Lays what has been drawn before the flat front of a carton (its faces since `first`, at -deep / 2) onto the wall as it has come to stand, cut where that is bent."""
    if box is None:
        return
    inv = np.linalg.inv(m.frames[-1])
    v = np.vstack(m.verts)
    old = [(v[list(f)] @ inv[:3, :3].T + inv[:3, 3], m.mats[first + i], m.tints[first + i]) for i, f in enumerate(m.faces[first:])]
    for kept in (m.faces, m.uvs, m.mats, m.tints, m.smooth, m.normals):
        del kept[first:]
    for p, mat, t in old:
        parts = [np.c_[p[:, [0, 2]], p[:, 1]]]
        for at, d in [((x, 0.0), (0.0, 1.0)) for x in box.x[1:-1]] + [((0.0, z), (1.0, 0.0)) for z in box.z[1:-1]]:
            parts = [q for w in parts for q in split(w, np.array(at), np.array(d)) if q is not None]
        for q in parts:
            m.add(np.c_[q[:, 0], q[:, 2] + deep / 2 + box.front(q[:, 0], q[:, 1]), q[:, 1]], [range(len(q))], mat, tuple(t[0]))


def carton(m: Fine, size: Vec, tint: Tint, far: bool, open_: bool = True, flaps: Sequence[float] = (0.7, 0.3, -0.5, 0.9), wet: Callable[[Array], Array] | None = None, cells: tuple[int, int] = (1, 3), tape: bool = True) -> Box | None:
    """A box standing on its frame's floor. flaps: how far each hangs (0 level, 1 at 45 degrees down, below 0 up), front, right, back, left. Its walls belly, its edges are rolled, its upper corners have been knocked in and its flaps
    spring. tape: what is left of the brown tape. Returns how its front wall stands, for `printed`."""
    if far:
        _plain(m, size, tint, open_, flaps, wet, cells)
        return None
    w, d, h = size[0] / 2, size[1] / 2, size[2]
    rng = np.random.default_rng(int(1000 * (size[0] + 7 * size[1] + 31 * size[2])))
    r = min(0.007, 0.05 * min(size))
    small = min(1.0, min(size) / 0.3)
    # Round the box: four walls in four pieces each, a rolled edge between them.
    ring, wall, across = [], [], []
    for i, (o, half, deep) in enumerate((((0, -1), w, d), ((1, 0), d, w), ((0, 1), w, d), ((-1, 0), d, w))):
        along = np.array((-o[1], o[0]))
        for s in np.linspace(-1, 1, 5):
            ring.append(along * s * (half - r) + np.array(o) * deep)
            wall.append(i)
            across.append(s)
        mid = along * (half - r) + np.array(o) * (deep - r)
        ring.append(mid + (along + np.array(o)) * r * np.sqrt(0.5))
        wall.append(-1)
        across.append(1.0)
    ring, wall, across = np.array(ring), np.array(wall), np.array(across)
    foot = [0.0, min(0.05, 0.12 * h), min(0.15, 0.3 * h)] if wet is not None else [0.0]
    z = np.r_[foot, np.linspace(foot[-1], h, 3)[1:] - (0.06 * h, 0)]
    belly = rng.uniform(0.005, 0.011, 4) * small
    lean = rng.uniform(-0.7, 0.7, 4)
    n = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)], float)
    knock = rng.uniform(0.15, 1, 4) ** 2 * small
    corner = np.array([(-w, -d), (w, -d), (w, d), (-w, d)])
    rows = []
    for zz in z:
        v = zz / h
        q = np.c_[ring, np.full(len(ring), zz)]
        for i in range(4):
            on = wall == i
            # Fullest a little below its middle; its upper edge is free, its foot goes soft with the wet and spreads.
            out = belly[i] * np.clip(1 - across[on] ** 2, 0, 1) * (np.sin(np.pi * v**0.8) + (0.55 if open_ else 0.1) * v) * (1 + lean[i] * 0.4 * across[on])
            q[on, :2] += out[:, None] * n[i]
        if wet is not None:
            q[:, :2] *= 1 + 0.010 * np.exp(-((zz / 0.06) ** 2))
        for i in range(4):
            near = np.exp(-(((ring - corner[i]) ** 2).sum(1) + (h - zz) ** 2) / 0.075**2) * knock[i]
            q[:, :2] -= near[:, None] * np.sign(corner[i]) * 0.016
            q[:, 2] -= near * 0.020
        rows.append(q)
    p = np.array(rows)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    k = len(ring)
    # The tide the wet has left is no straight line.
    tide = 0.022 * np.sin(run * 13 + rng.uniform(0, 6)) + 0.012 * np.sin(run * 31 + rng.uniform(0, 6))

    def shade(t: Tint, q: Array, off: Array | float = 0.0) -> Array:
        much = np.ones(len(q)) if wet is None else wet(q + np.c_[np.zeros((len(q), 2)), np.broadcast_to(off, len(q))])
        return np.c_[np.asarray(t[:3]) * much[:, None], np.full(len(q), 0.2)]
    j, i = np.meshgrid(np.arange(len(z) - 1), np.arange(k), indexing="ij")
    f = np.stack([j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i], -1).reshape(-1, 4)
    uv = np.stack([np.tile(run, len(z)), np.repeat(z, k)], -1)
    m.add(p.reshape(-1, 3), f.tolist(), "paper", shade(tint, p.reshape(-1, 3), np.tile(tide, len(z)) * (np.repeat(z, k) > 0.01)), uv, smooth=True)
    inner = dark(tint, 0.8)
    brown = (*np.minimum(1, np.array(tint[:3]) * 1.3), 0.0)
    if open_:
        # Its inside, plainer: only what shows from above.
        some = np.array([q for q in range(k) if wall[q] >= 0 and round(across[q] * 2) % 2 == 0])
        deep = 1 - THICK / np.array((w, d))
        v = np.vstack([p[g][some] * (*deep, 1) for g in (-1, 0)])
        v[-len(some) :, 2] = 0.012
        c = len(some)
        m.add(v, [(e, c + e, c + (e + 1) % c, (e + 1) % c) for e in range(c)], "paper", np.vstack([shade(inner, v[:c]), shade(dark(inner, 0.6), v[c:])]))
        m.poly([(-w + THICK, -d + THICK, 0.012), (w - THICK, -d + THICK, 0.012), (w - THICK, d - THICK, 0.012), (-w + THICK, d - THICK, 0.012)], "paper", dark(tint, 0.55))
    torn_ = int(rng.integers(0, 2)) * 2
    for i in range(4):
        edge = p[-1][wall == i]
        o = np.array((*n[i], 0.0))
        long = min((d, w, d, w)[i], 0.24)
        if open_:
            bend = np.pi / 2 + np.arctan(flaps[i])
            q = sprung(edge, o, (0, 0, 1.0), long, bend, rng.uniform(-0.12, 0.5), rng.uniform(-0.16, 0.16), rng.uniform(0.002, 0.012), r)
            leaf(m, q, tint, inner, wet, back=(0, 2, 4, 6) if bend < 1.2 else (1, 3, 4, 6))
        elif i % 2 == 0:
            # Shut: two leaves that meet in the middle and would rather not, where nothing stands on them.
            q = sprung(edge, -o, (0, 0, 1.0), d, np.pi / 2, 0.0, 0.0, 0.0, r, 2, 2)
            q[1:, :, 0] *= (w + 0.0015) / (w - r)
            q[..., 2] = np.minimum(q[..., 2], h + 0.001)
            q[-1, :, 1], q[-1, :, 2] = o[1] * 0.002, h - 0.002
            leaf(m, q, tint, inner, wet, cut="t", back=(3, 4))
        if tape and small > 0.6 and open_ and i == torn_:
            # Brown tape: cut along the slit once, and what is left of it has come loose at one end.
            a, b = q[-3][[1, 2]], q[-1][[1, 2]]
            u = np.linspace(0.05, 1.18, 4)[:, None]
            m0, m1 = a[0] * 0.7 + a[1] * 0.3, b[0] * 0.7 + b[1] * 0.3
            side = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0]) * 0.026
            face = np.cross(side, m1 - m0)
            face /= np.linalg.norm(face)
            mid = m0 + (m1 - m0) * u + face * (0.0012 + 0.014 * np.clip(u - 0.85, 0, 1) / 0.33)
            v = np.vstack([mid - side, mid + side])
            for t in (1, -1):
                m.add(v, [(e, 4 + e, 5 + e, 1 + e)[::t] for e in range(3)], "plastic", brown, smooth=True)
    if not open_ and tape:
        a, b = p[-1][(wall == 1) & (across == 0)][0][0] + 0.0012, p[-1][(wall == 3) & (across == 0)][0][0] - 0.0012
        top = h + 0.0012
        line = np.array([(b, 0, h - 0.10), (b, 0, h - 0.006), (b + 0.005, 0, top), (0, 0, top), (a - 0.005, 0, top), (a, 0, h - 0.006), (a, 0, h - 0.085)])
        v = np.vstack([line + (0, 0.027, 0), line - (0, 0.027, 0)])
        g = len(line)
        m.add(v, [(e, g + e, g + e + 1, e + 1) for e in range(g - 1)], "plastic", brown, smooth=True)
    face = wall == 0
    return Box(ring[face, 0], z, p[:, face, 1])


def trodden(m: Fine, wide: tuple[float, float], high: float, over: float, tint: Tint, far: bool, bent: Sequence[float], wet: Callable[[Array], Array] | None = None, gap: float = 0.006) -> None:
    """A carton with its bottom slit and pressed flat: two layers joined at both ends, a long side and a short one next to each other, its flaps in rows above and below with slots between. Stands on z 0, printed side toward -y, x from
    the middle. wide: long and short side. over: length of its flaps. bent: how far each of its eight flaps has come out of the plane, radians: front above left, right, front below, back above, back below."""
    total = sum(wide)
    x0, x1, x2 = -total / 2, -total / 2 + wide[0], total / 2
    z0, z1 = over, over + high
    for layer, (y, face) in enumerate(((0.0, 1), (gap + THICK, -1))):
        # The rear layer has its long side where the front one has its short one.
        a, b, c = (x0, x1, x2) if layer == 0 else (x2, x2 - wide[0], x0)
        for q0, q1 in ((a, b), (b, c)):
            panel(m, (q0, y, z0), (q1, y, z0), (q0, y, z1), tint, far, wet=wet, cells=(2, 3), inner=dark(tint, 0.85))
            slot = 0.004 * face
            for k, (z, s) in enumerate(((z1, 1), (z0, -1))):
                ang = bent[layer * 4 + k * 2 + (q0 != a)]
                out = np.array((0, -np.sin(ang) * face, np.cos(ang) * s))
                e0, e1 = (q0 + slot, y, z), (q1 - slot, y, z)
                flap(m, *((e0, e1) if s > 0 else (e1, e0)), out, over, tint, far, 0.0 if abs(ang) < 0.3 else 0.25, 0.004, wet=wet, inner=dark(tint, 0.85))
        if not far and layer == 0:
            for x in (x0, x2):  # Its folded ends, round.
                t = np.linspace(-np.pi / 2, np.pi / 2, 4)
                s = -1 if x == x0 else 1
                r = (gap + THICK) / 2
                v = np.array([(x + s * r * np.cos(q), r + r * np.sin(q), z) for z in (z0, z1) for q in t])
                m.add(v, [(i, i + 1, 5 + i, 4 + i)[:: s] for i in range(3)], "paper", dark(tint, 0.95), smooth=True)


def ink(m: Fine, pts: Sequence[tuple[float, float]], wide: float, y: float, tint: Tint, n: int = 0) -> None:
    """A printed line on a wall at y, seen from -y."""
    p = np.asarray(pts, float)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    s = np.stack([-d[:, 1], d[:, 0]], -1) * wide / 2
    v = np.vstack([np.c_[(p + s)[:, 0], np.full(len(p), y), (p + s)[:, 1]], np.c_[(p - s)[:, 0], np.full(len(p), y), (p - s)[:, 1]]])
    k = len(p)
    m.add(v, [(k + i, k + i + 1, i + 1, i) for i in range(k - 1)], "paper", tint)


def print_bicycle(m: Fine, x: float, z: float, s: float, y: float, col: str = "#2a4a80") -> None:
    """A child's bicycle as it is printed on the carton it came in, `s` from wheel to wheel."""
    t, c = plain(col, "paper"), np.linspace(0, 2 * np.pi, 19)
    at = lambda u, v: (x + u * s, z + v * s)
    w = 0.028 * s
    for u in (-0.5, 0.5):
        ink(m, [at(u + 0.27 * np.cos(q), 0.27 * np.sin(q)) for q in c], w * 1.3, y, t)
    for line in (((-0.5, 0), (-0.08, -0.02), (-0.2, 0.42), (-0.5, 0)), ((-0.08, -0.02), (0.36, 0.38)), ((-0.17, 0.32), (0.34, 0.45)), ((0.5, 0), (0.33, 0.52), (0.31, 0.66), (0.2, 0.7)), ((-0.32, 0.45), (-0.08, 0.45))):
        for p, q in itertools.pairwise(line):
            ink(m, [at(*p), at(*q)], w, y - 0.0002, t)


def arrows(m: Fine, x: float, z: float, s: float, y: float, col: str) -> None:
    """This side up."""
    t = plain(col, "paper")
    for u in (-0.32, 0.32):
        q = lambda a, b, u=u: (x + (u + a) * s, y, z + b * s)
        m.poly([q(-0.07, 0), q(0.07, 0), q(0.07, 0.55), q(-0.07, 0.55)], "paper", t)
        m.poly([q(-0.2, 0.55), q(0.2, 0.55), q(0, 1.0)], "paper", t)
    m.poly([(x - 0.6 * s, y, z - 0.16 * s), (x + 0.6 * s, y, z - 0.16 * s), (x + 0.6 * s, y, z - 0.09 * s), (x - 0.6 * s, y, z - 0.09 * s)], "paper", t)


__all__ = ["KRAFT", "arrows", "carton", "dark", "flap", "ink", "leaf", "panel", "print_bicycle", "printed", "sprung", "trodden"]
