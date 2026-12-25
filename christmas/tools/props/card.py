"""Corrugated card: panels with thickness whose cut edges show their flutes, cartons with flaps that were once taped down, and cartons trodden flat."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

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


def carton(m: Fine, size: Vec, tint: Tint, far: bool, open_: bool = True, flaps: Sequence[float] = (0.7, 0.3, -0.5, 0.9), wet: Callable[[Array], Array] | None = None, cells: tuple[int, int] = (1, 3)) -> None:
    """A box standing on its frame's floor. flaps: how far each hangs (0 level, 1 at 45 degrees down, below 0 up), front, right, back, left. Its walls belly, its upper corners have been knocked in."""
    w, d, h = size[0] / 2, size[1] / 2, size[2]
    rng = np.random.default_rng(int(1000 * (size[0] + 7 * size[1] + 31 * size[2])))
    knock = np.zeros((4, 3)) if far else rng.uniform(0, 1, (4, 3)) ** 2 * (0.03, 0.03, 0.02)
    c = [(-w, -d), (w, -d), (w, d), (-w, d)]
    lid = [np.array((p[0] * (1 - k[0]), p[1] * (1 - k[1]), h - k[2])) for p, k in zip(c, knock)]
    foot = [np.array((*p, 0.0)) for p in c]
    for i in range(4):
        j = (i + 1) % 4
        panel(m, foot[i], foot[j], lid[i], tint, far, d=lid[j], wet=wet, cells=cells if wet is not None else (1, 1))
    if not open_:
        s = 0.0015
        half = [(lid[0] + lid[3]) / 2, (lid[1] + lid[2]) / 2]
        up = np.array((0, 0, s))
        panel(m, lid[0] + up, lid[1] + up, half[0] + up - (0, s, 0), tint, far, d=half[1] + up - (0, s, 0), cut="t", wet=wet)
        panel(m, lid[2] + up, lid[3] + up, half[1] + up + (0, s, 0), tint, far, d=half[0] + up + (0, s, 0), cut="t", wet=wet)
        if not far:  # Brown tape over the joint and a hand's breadth down each side.
            t = (*np.minimum(1, np.array(tint[:3]) * 1.3), 0.0)
            z = h - knock[:, 2].mean() + 0.004
            m.poly([(-w, -0.028, z), (w, -0.028, z), (w, 0.028, z), (-w, 0.028, z)], "plastic", t)
            for x, q in ((w + 0.001, 1), (-w - 0.001, -1)):
                m.poly([(x, -0.028 * q, z - 0.09), (x, 0.028 * q, z - 0.09), (x, 0.028 * q, z), (x, -0.028 * q, z)], "plastic", t)
        return
    panel(m, foot[0] + (0, 0, 0.012), foot[1] + (0, 0, 0.012), foot[3] + (0, 0, 0.012), dark(tint, 0.6), far)
    for i, (o, drop, long) in enumerate(zip(((0, -1), (1, 0), (0, 1), (-1, 0)), flaps, (d, w, d, w))):
        flap(m, lid[i], lid[(i + 1) % 4], (o[0], o[1], -drop), min(long, 0.24), tint, far, 0.0 if far else -rng.uniform(0.05, 0.5), rng.uniform(0, 0.012), wet=wet)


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


__all__ = ["KRAFT", "arrows", "carton", "dark", "flap", "ink", "panel", "print_bicycle", "trodden"]
