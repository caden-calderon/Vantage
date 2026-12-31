"""Wreaths and what goes with them: a wire frame, a ring of sprigs that is thick from every side, the string wound round it with a husk for each bulb, berries, cones, and bows of real ribbon.
Knows only the kit, so that rooms (tools/rooms/trees.py) can hang the same ones. A wreath's own frame: the wall is y 0, -y comes toward us, its middle is the origin."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from kit import Mesh, Tint, srgb
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GREEN: Tint = srgb("#0d1a10", "plastic")
LEAF: Tint = (0.44, 0.68, 0.43, 0.0)
TWIGS = {"small": (0.29, 0.71, 0.73, 0.94, 0.855), "middle": (0.075, 0.895, 0.39, 0.69, 0.6), "tip": (0.075, 0.42, 0.39, 0.64, 0.51)}
"""Where on the `sprig` picture: u from tip to stem, v from edge to edge, and the v their stem lies at. tip: the outer end of the middle one."""
Bulb = Callable[[int, np.ndarray, np.ndarray], None]


def unit(v: Sequence[float] | np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def dim(t: Tint, k: float) -> Tint:
    return (*(min(1.0, c * k) for c in t[:3]), t[3])


def husk(m: Mesh, at: np.ndarray, way: np.ndarray, wire: np.ndarray | None = None, tint: Tint = GREEN, long: float = 0.02, sides: int = 7) -> None:
    """The socket of a small bulb: a ribbed sleeve, wider at its mouth, with the collar where the two wires go in. wire: the way they run."""
    way = unit(way)
    m.tube([at - way * 0.004, at + way * 0.002, at + way * long], [0.002, 0.0033, 0.0036], "plastic", min(sides, 6), tint, caps=False)
    if wire is not None:
        w = unit(wire) * 0.009
        m.tube([at - w, at - way * 0.002, at + w], [0.0014, 0.0026, 0.0014], "plastic", 3, tint, caps=False)


def twisted(m: Mesh, line: np.ndarray, r: float = 0.0021, tint: Tint = GREEN) -> None:
    """Two wires turned round each other along the points, which should lie a centimetre apart: one bar whose uneven section turns."""
    p = np.asarray(line, float)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < 0.9 else (1, 0, 0))
    rings = []
    for i, a in enumerate(run * 2 * math.pi / 0.036):
        u = unit(u - d[i] * (u @ d[i]))
        w = np.cross(d[i], u)
        for k, wide in ((0, 1.0), (1, 0.62), (2, 0.62)):
            q = a + k * 2 * math.pi / 3
            rings.append(p[i] + r * wide * (math.cos(q) * u + math.sin(q) * w))
    n = len(p)
    faces = [(i * 3 + k, i * 3 + (k + 1) % 3, i * 3 + 3 + (k + 1) % 3, i * 3 + 3 + k) for i in range(n - 1) for k in range(3)]
    m.add(np.array(rings), faces, "plastic", tint, np.array([(k * 0.002, s) for s in run for k in range(3)]), smooth=True)


def twig(m: Mesh, root: np.ndarray, way: np.ndarray, face: np.ndarray, long: float, tint: Tint, rng: np.random.Generator, kind: str = "small", curl: float = 0.0, both: bool = False, deep: float = 0.45, wide: float = 1.15,
         wall: float | None = None, bends: int = 2) -> None:
    """One sprig from its stem along `way`, its front toward `face`; curl: how far its tip bends toward that front, against its length. wall: nothing goes behind that y."""
    way = unit(way)
    side = unit(np.cross(way, face))
    front = np.cross(side, way)
    u0, u1, v0, v1, stem = TWIGS[kind]
    scale, s = long / (u1 - u0), np.linspace(0, 1, bends + 1)
    line = root + np.outer(s * long, way) + np.outer(s**2 * curl * long, front)
    if rng.random() < 0.5:
        v0, v1 = v1, v0
    a, b = line + side * (v0 - stem) * scale * wide, line + side * (v1 - stem) * scale * wide
    v = np.vstack([a, b])
    if wall is not None:
        v[:, 1] = np.minimum(v[:, 1], wall)
    u = u1 + (u0 - u1) * s
    uv = np.vstack([np.c_[u, np.full(len(s), v0)], np.c_[u, np.full(len(s), v1)]])
    shade = np.tile(deep + (1.1 - deep) * s, 2)
    c = np.c_[np.minimum(shade[:, None] * np.array(tint[:3]), 1), np.zeros(len(shade))]
    k = bends + 1
    f = [(i, i + 1, k + i + 1, k + i) for i in range(bends)]
    if np.cross(v[1] - v[0], v[k] - v[0]) @ front < 0:
        f = [q[::-1] for q in f]
    m.add(v, f, "sprig", c, uv, smooth=True)
    if both:
        m.add(v - front * 0.0015, [q[::-1] for q in f], "sprig", c * (0.85, 0.85, 0.85, 1), uv, smooth=True)


def bough(m: Mesh, line: np.ndarray, thick: float, rng: np.random.Generator, tint: Tint = LEAF, wall: np.ndarray | None = None, closed: bool = False, dense: float = 1.0, long: float = 0.115, behind: float | None = None, core: int = 8, heart: float = 0.52) -> None:
    """Evergreen bound round a wire along the points: a dark heart, sprigs lying round it like shingles on every side, and between them others that stand out, so that it has a depth and no flat side.
    thick: how far from the wire the sprigs begin to part. wall: unit way toward what it hangs on; there it is flat. behind: the y nothing goes behind."""
    p = np.asarray(line, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    d = np.gradient(p, axis=0)
    if closed:
        d[0] = d[-1] = p[1] - p[-2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = max(3, round(run[-1] / (0.05 if not closed else 0.062)))
    s = np.linspace(0, run[-1], n + 1)
    wave = 1 + (0.12 * np.sin(np.arange(n + 1) * 2.1) if not closed else 0.12 * np.sin(np.arange(n + 1) / n * 2 * math.pi * max(3, n // 4)))
    m.tube(np.stack([np.interp(s, run, p[:, k]) for k in range(3)], -1), heart * thick * wave, "needles", core, (0.13, 0.155, 0.12, 0), caps=not closed)
    many = max(6, round(run[-1] / 0.0052 * dense))
    turn = rng.uniform(0, 6.28)
    for i in range(many):
        at = (i + rng.uniform(0.1, 0.9)) / many * run[-1]
        c, t = (np.array([np.interp(at, run, q[:, k]) for k in range(3)]) for q in (p, d))
        t = unit(t)
        e = unit(np.cross(t, wall if wall is not None else (0, 0, 1.0) if abs(t[2]) < 0.9 else (1.0, 0, 0)))
        o_ = np.cross(e, t)  # away from the wall, if there is one
        if wall is not None and o_ @ wall > 0:
            o_ = -o_
        a = turn + i * 2.399963 + rng.normal(0, 0.15)
        out = math.cos(a) * o_ + math.sin(a) * e
        back = 0.0 if wall is None else float(out @ wall)
        if back > (0.55 if not closed else 0.2) or (closed and i % 2 and out @ (c * (1, 0, 1)) < -0.045):
            continue  # against the door, and every other one within the ring, nobody sees any
        g = float(np.clip(rng.normal(1.0, 0.2), 0.6, 1.5))
        green = (g * tint[0] * rng.uniform(0.85, 1.25), g * tint[1], g * tint[2] * rng.uniform(0.85, 1.1), 0)
        size = long * rng.uniform(0.72, 1.2) * (1 - 0.35 * max(back, 0))
        sway = np.cross(t, out) * rng.normal(0, 0.3)
        if i % 3:  # lies along it, its tip lifted
            go, root, face, curl = t * rng.uniform(0.75, 1.1) + out * rng.uniform(0.35, 0.72) + sway, c + out * thick * rng.uniform(0.3, 0.62), out + sway * 0.4, rng.uniform(0.0, 0.16)
        else:  # stands out
            go, root, face, curl = out * rng.uniform(0.65, 1.0) + t * rng.uniform(0.45, 0.9) + sway, c + out * thick * 0.25, np.cross(t, out) * rng.choice((-1, 1)) + t * rng.normal(0, 0.5) + out * 0.2, rng.uniform(-0.08, 0.14)
            size *= 0.86
        # Needles stand round a stem on all sides: two cards leaning together like a roof over it, or, where it stands out and is seen from anywhere, two through each other.
        w, go = rng.uniform(0.62, 0.8), unit(go)
        if i % 3:
            side = unit(np.cross(go, face))
            for s_ in (-1, 1):
                twig(m, root - out * 0.003 + go * size * 0.03 * s_, go, unit(face) + side * 0.62 * s_, size, green, rng, curl=curl, wall=behind, deep=0.34, wide=w, bends=1)
        else:
            twig(m, root, go, face, size, green, rng, curl=curl, both=True, wall=behind, deep=0.34, wide=w, bends=1)
            twig(m, root + go * size * 0.04, go, np.cross(go, unit(face)), size * 0.95, green, rng, both=True, wall=behind, deep=0.3, wide=w * 0.92, bends=1)


def berries(m: Mesh, at: np.ndarray, out: np.ndarray, rng: np.random.Generator, many: int = 5, r: float = 0.0062, tint: Tint | None = None, reach: float = 0.035) -> None:
    """A sprig of them: one stem that parts, a berry on every end."""
    red, stem = tint or srgb("#8a0d12", "plastic"), srgb("#4a3a22", "paint")
    out = unit(out)
    fork = at + out * reach * 0.45
    m.tube([at, fork], [0.0016, 0.0013], "paint", 3, stem, caps=False)
    a0 = rng.uniform(0, 6.28)
    u = unit(np.cross(out, (0.3, 0.2, 1.0)))
    w = np.cross(out, u)
    for k in range(many):
        a = a0 + k * 2.4
        wide = 0.0 if k == 0 else rng.uniform(0.55, 0.95)
        go = unit(out + (math.cos(a) * u + math.sin(a) * w) * wide)
        end = fork + go * reach * rng.uniform(0.5, 0.72)
        q = r * rng.uniform(0.85, 1.15)
        m.tube([fork, end - go * q * 0.9], 0.0008, "paint", 3, stem, caps=False)
        v, f, uv = [], [], []
        rings, sides = 4, 7
        e1 = unit(np.cross(go, (0.2, 1.0, 0.3)))
        e2 = np.cross(go, e1)
        for i in range(rings + 1):
            t = math.pi * i / rings
            for j in range(sides + 1):
                b = 2 * math.pi * j / sides
                v.append(end + q * (math.sin(t) * (math.cos(b) * e1 + math.sin(b) * e2) - math.cos(t) * go))
                uv.append((b * q, t * q))
        g = sides + 1
        f = [tuple(dict.fromkeys(((i * g + j) if i else j, (i * g + j + 1) if i else j, (i + 1) * g + (j + 1 if i < rings - 1 else j), (i + 1) * g + j))) for i in range(rings) for j in range(sides)]
        c = np.tile(dim(red, float(rng.uniform(0.75, 1.2))), (len(v), 1))
        c[-(sides + 1) :, :3] = 0.03  # the eye where its flower was
        m.add(np.array(v), f, "plastic", c, np.array(uv), smooth=True)


def cone(m: Mesh, at: np.ndarray, way: np.ndarray, rng: np.random.Generator, long: float = 0.05, tint: Tint | None = None) -> None:
    """A pine cone, open: scales in spirals round a dark heart, each with a paler lip."""
    t = tint or srgb("#6b4a30", "paint")
    way = unit(way)
    u = unit(np.cross(way, (0.2, 0.1, 1.0)))
    w = np.cross(way, u)
    wide = lambda s: long * 0.34 * math.sin(math.pi * min(1, 0.16 + 0.8 * s)) ** 0.75
    s = np.linspace(0, 1, 4)
    m.tube([at + way * long * q for q in s], [max(0.001, 0.62 * wide(q)) for q in s], "paint", 5, dim(t, 0.3), caps=True)
    many = 26
    for k in range(many):
        q = (k + 0.5) / many
        a = k * 2.399963
        out = math.cos(a) * u + math.sin(a) * w
        side = np.cross(way, out)
        r, b = wide(q), long * 0.175 * (1.1 - 0.5 * q)
        lift = 0.25 + 0.9 * q
        root = at + way * long * (q * 0.92) + out * r * 0.35
        lip = root + unit(out + way * lift) * (r * 0.8 + 0.003)
        v = np.array([root - side * b * 0.35, root + side * b * 0.35, lip + side * b * 0.62, lip + unit(out + way * lift) * 0.0028, lip - side * b * 0.62])
        tone = float(rng.uniform(0.8, 1.2))
        c = np.array([dim(t, 0.35), dim(t, 0.35), dim(t, tone), dim(t, 1.75 * tone), dim(t, tone)])
        up = np.cross(v[1] - v[0], v[2] - v[0]) @ (way - out * 0.4) > 0
        f = [(0, 1, 2, 3, 4)]
        m.add(v, f if up else [q_[::-1] for q_ in f], "paint", c)
        m.add(v - way * 0.0012, [q_[::-1] for q_ in f] if up else f, "paint", c * (0.6, 0.6, 0.6, 1))


def band(m: Mesh, line: np.ndarray, across: np.ndarray, tint: Tint, tone: np.ndarray, mat: str = "cloth_plain", thick: float = 0.0014, cup: Sequence[float] | float = 0.0, notch: float = 0.0) -> None:
    """Ribbon along the points: two sides and its edges. across: from its middle to its edge, for each point; cup: how far its middle bulges toward its front, notch: how deep a swallow's tail is cut in its end."""
    p, a = np.asarray(line, float), np.asarray(across, float)
    d = np.gradient(p, axis=0)
    n = np.cross(d, a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    k = len(p)
    mid = p + n * np.broadcast_to(np.asarray(cup, float), (k,))[:, None]
    mid[-1] -= unit(d[-1]) * notch
    hem = 0.8
    lift = 0.36 * (mid - p)
    cols = [p - a, p - a * hem + lift, mid, p + a * hem + lift, p + a]
    front = np.vstack(cols)
    back = np.vstack([cols[0], cols[2], cols[4]]) - np.tile(n, (3, 1)) * thick
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    w = np.linalg.norm(a, axis=1)

    def sheet(v: np.ndarray, shades: Sequence[float], at: Sequence[float], want: int) -> None:
        # In triangles: where it twists, front and back would else be parted along different corners and stand in each other.
        f = [q for j in range(len(at) - 1) for i in range(k - 1) for q in ((j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1), (j * k + i, (j + 1) * k + i + 1, j * k + i + 1))]
        if (np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]]) @ n[0]) * want < 0:
            f = [q[::-1] for q in f]
        uv = np.c_[np.concatenate([w * q for q in at]), np.tile(run, len(at))]
        e = uv[list(f[0])]
        if np.linalg.det(np.array([e[1] - e[0], e[2] - e[0]])) < 0:  # mirrored, its weave would be lit from the wrong side
            uv = uv * (-1, 1)
        c = np.concatenate([tone * q for q in shades])[:, None] * np.array(tint[:3])
        m.add(v, f, mat, np.c_[np.clip(c, 0, 1), np.full(len(v), tint[3])], uv, smooth=True)

    sheet(front, (1.12, 0.74, 1.0, 0.74, 1.12), (-1, -hem, 0, hem, 1), 1)  # its hem is turned in over a wire: a groove along the seam
    sheet(back, (0.72, 0.72, 0.72), (-1, 0, 1), -1)
    c = np.c_[np.clip(np.tile(tone, 2)[:, None] * np.array(tint[:3]) * 1.25, 0, 1), np.full(2 * k, tint[3])]
    for j, s in ((0, -1), (2, 1)):  # its edges
        q = np.vstack([cols[2 * j], back[j * k : j * k + k]])
        e = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
        away = np.cross(q[1] - q[0], q[k] - q[0]) @ (a[0] * s) < 0
        m.add(q, [g[::-1] for g in e] if away else e, mat, c, np.vstack([np.c_[w * s, run]] * 2))


def smoothed(p: np.ndarray, step: float) -> np.ndarray:
    """Points a step apart along a line, its corners taken off."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, run[-1], max(3, round(run[-1] / step)))
    q = np.stack([np.interp(s, run, p[:, k]) for k in range(3)], -1)
    for _ in range(2):
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return q


class Skin:
    """What has been built last, asked how far out it stands: where on a door or a wall something can be fastened. In the frame that is current."""

    def __init__(self, m: Mesh, pane: Mesh | None = None, last: int = 9000) -> None:
        inv = np.linalg.inv(m.frames[-1])
        v = np.vstack(m.verts) @ inv[:3, :3].T + inv[:3, 3]
        faces = [f for f, q in zip(m.faces[-last:], m.mats[-last:], strict=True) if q not in ("sprig", "needles", "snow", "plastic", "curtain", "lit")]
        if pane is not None and pane.verts:  # the glass of a storm door
            k = len(v)
            v = np.vstack([v, np.vstack(pane.verts) @ inv[:3, :3].T + inv[:3, 3]])
            faces += [tuple(i + k for i in f) for f in pane.faces[-400:]]
        self.tree = BVHTree.FromPolygons(v.tolist(), faces)

    def __call__(self, x: float, z: float, ahead: float = 0.5) -> float | None:
        """The y of what one meets there, coming from the street."""
        hit = self.tree.ray_cast(Vector((x, -ahead, z)), Vector((0, 1, 0)), ahead + 0.4)[0]
        return None if hit is None else float(hit.y)

    def edge(self, x: float, z: float, way: tuple[float, float], far: float, sure: float = 9.0) -> tuple[float, float]:
        """From there on along the surface to where it steps out or in: how far, and how high it was. sure: from so far on a small step will do, for a storm door lies nearly flush with its frame."""
        y = self(x, z)
        if y is None:
            return far, 0.0
        for s in np.arange(0.01, far, 0.008):
            q = self(x + way[0] * s, z + way[1] * s)
            if q is None or abs(q - y) > (0.016 if s < sure else 0.007):
                return float(s) - 0.004, y
            y = q
        return far, y


def leaf(skin: Skin, r: float) -> tuple[float, float, float] | None:
    """Whether what a wreath of radius r hangs on (y about 0) is a door that stands free: how far its edges are to the left and right of the middle, and its y. Holes in it, for a pane, do not count as its end."""
    for z in (-0.6 * r, 0.0, r + 0.12, -r - 0.15):
        x = np.arange(-0.66, 0.665, 0.012)
        y = np.array([q if (q := skin(float(u), z)) is not None else 9.0 for u in x])
        on = np.abs(y) < 0.045
        if on.sum() < 6:
            continue
        a, b = float(x[on][0]), float(x[on][-1])
        if a > -0.62 and b < 0.62 and b - a > 0.55 and a < -0.2 and b > 0.2:
            return a - 0.004, b + 0.004, float(np.median(y[on]))
    return None


def boxed(m: Mesh, r: float, thick: float) -> None:
    """Where there is neither a crack nor a wall for a socket: two batteries in a green box, wired to the frame behind the bough, its switch below."""
    at = np.array([-0.35 * r, -0.013, -0.93 * r])
    m.bevel_box(at - (0.034, 0.011, 0.017), at + (0.034, 0.011, 0.017), 0.004, "plastic", dim(GREEN, 1.6))
    m.box(at + (0.012, -0.008, -0.0195), at + (0.022, -0.002, -0.016), "plastic", dim(GREEN, 3.0))
    twisted(m, smoothed(np.array([at + (0.03, 0, 0.012), at + (0.045, -0.004, 0.02), at + (0.05, -0.02, 0.03 + 0.3 * thick)]), 0.012))


def lead(m: Mesh, skin: Skin | None, a: np.ndarray, far: float, deep: float, side: int = -1) -> None:
    """The end of a wreath's string from `a`, where it leaves the bough: flat along the door to the crack at its edge, `far` away on that side, and in; two bits of tape hold it. deep: the y of the door there."""
    low = min(0.05, 0.2 * far)
    path = [a, a + (side * 0.012, -0.002, -0.006)]
    for t in np.linspace(0.12, 1, max(4, round(far / 0.035))):
        p = np.array([a[0] + side * far * t, 0.0, a[2] - low * math.sin(math.pi * min(1, t * 1.15)) - 0.02 * t])
        s = skin(p[0], p[2]) if skin and t < 0.97 else deep
        path.append(np.array([p[0], (deep if s is None else min(s, deep + 0.004)) - 0.0032, p[2]]))
    path += [path[-1] + (side * 0.005, 0.012, -0.004), path[-1] + (side * 0.007, 0.05, -0.006)]
    twisted(m, smoothed(np.array(path), 0.012))
    for t in (0.35, 0.8):
        p = path[round(t * (len(path) - 3))]
        m.box((p[0] - 0.009, p[1] - 0.0026, p[2] - 0.016), (p[0] + 0.009, p[1] + 0.0028, p[2] + 0.016), "paper", srgb("#cfcabb", "paper"), skip="k")


def plugged(m: Mesh, a: np.ndarray, drop: float) -> None:
    """The end of a wreath's string indoors: down the wall (y 0) to a socket of its own, `drop` below."""
    x, z = float(a[0]), float(a[2]) - drop
    path = [a, a + (-0.004, 0, -0.02), (x - 0.012, -0.005, z + 0.6 * drop), (x + 0.004, -0.005, z + 0.25 * drop), (x + 0.012, -0.03, z - 0.012), (x + 0.004, -0.038, z + 0.004)]
    twisted(m, smoothed(np.array([np.asarray(q, float) for q in path]), 0.012))
    ivory = srgb("#d8d0bc", "plastic")
    m.bevel_box((x - 0.035, -0.006, z - 0.075), (x + 0.035, 0.006, z + 0.04), 0.003, "plastic", ivory)
    for q in (z + 0.002, z - 0.037):
        m.bevel_box((x - 0.0165, -0.0085, q - 0.014), (x + 0.0165, 0, q + 0.014), 0.0025, "plastic", dim(ivory, 0.93))
    m.bevel_box((x - 0.012, -0.034, z - 0.008), (x + 0.012, -0.008, z + 0.013), 0.004, "plastic", GREEN)


def bow(m: Mesh, at: Sequence[float], w: float, tint: Tint, fine: bool = True, tails: float = 1.9, rng: np.random.Generator | None = None, wide: float | None = None, small: bool = True) -> None:
    """Tied of wired ribbon: two full loops, two lesser ones behind and above them, a knot, two tails that hang and are cut to a swallow's. w: from the knot to the end of a loop; it hangs in front of `at`."""
    rng = rng or np.random.default_rng(int(abs(at[0]) * 1000 + w * 7919))
    c, half = np.asarray(at, float), (wide or 0.36 * w) / 2 * 1.25
    n = 12 if fine else 6
    t = np.linspace(0, 1, n)
    kinds = [(1.0, -4.0, 38.0, 0.0), (0.78, 34.0, 12.0, 0.006)] if fine and small else [(1.0, 2.0, 30.0, 0.0)]
    for size, up, tip, off in kinds[::-1]:
        for s in (-1, 1):
            turn, lean = math.radians(up + rng.uniform(-5, 5)), math.radians(tip + rng.uniform(-5, 5))
            out = np.array([s * math.cos(turn), -0.12, math.sin(turn)])
            out /= np.linalg.norm(out)
            puff = unit(np.array([0, -math.cos(lean), math.sin(lean)]) - out * (np.array([0, -math.cos(lean), math.sin(lean)]) @ out))
            across = np.cross(out, puff)
            long = w * size * rng.uniform(0.95, 1.05)
            # Out along its back, round at the end, and in again along its front.
            run = long * np.sin(math.pi * t) ** 0.8
            full = 0.30 * long * -np.sin(2 * math.pi * t) * np.sin(math.pi * t) ** 0.35
            line = c + (0, off - 0.008, 0) + np.outer(run, out) + np.outer(full + 0.05 * long, puff) - np.outer(0.10 * long * np.sin(math.pi * t) ** 2, (0, 0, 1.0))
            grip = np.clip(np.minimum(t, 1 - t) / 0.24, 0, 1)
            grip = grip * grip * (3 - 2 * grip)
            wide_ = half * size**0.5 * (0.3 + 0.7 * grip)
            tone = 0.45 + 0.6 * grip * (0.75 + 0.45 * np.clip(t * 1.5 - 0.3, 0, 1))
            band(m, line, np.outer(wide_, across), tint, tone, cup=0.006 * (1 - grip) + 0.0025)
    for s in (-1, 1):
        q = np.linspace(0, 1, 9 if fine else 4)
        long, spread = w * tails * rng.uniform(0.9, 1.08), s * w * rng.uniform(0.42, 0.62)
        x = spread * (q**0.8) + 0.05 * w * np.sin(q * 7 + s)
        y = -0.006 - 0.10 * w * np.sin(q * 5.2 + 0.6 * s) * q**0.5 - 0.03 * w
        line = c + np.c_[x, y, -long * q]
        grip = np.clip(q / 0.28, 0, 1)
        a = 0.5 * np.sin(q * 4 + s * 1.3)
        across = np.c_[np.cos(a), np.sin(a) * 0.8, 0.25 * s * np.ones(len(q))] * (half * (0.35 + 0.65 * grip))[:, None]
        band(m, line, across, tint, 0.6 + 0.4 * grip + 0.18 * np.sin(q * 9 + s), cup=0.006 * (1 - grip) + 0.001, notch=min(half * 0.9, 0.8 * long / (len(q) - 1)))
    z = np.linspace(-1, 1, 6 if fine else 3)
    bulge = 0.0045 + 0.42 * half * (1 - 0.55 * np.abs(z) ** 2.4)
    m.tube([c + (0, -0.012 - 0.012 * w / 0.1 - 0.002 * math.cos(k), k * half * 0.62) for k in z], bulge, "cloth_plain", 9 if fine else 5, dim(tint, 0.95))


def ring(m: Mesh, r: float, thick: float, rng: np.random.Generator, bulbs: Sequence[float] = (), bulb: Bulb | None = None, fine: bool = True, tint: Tint = LEAF, red: bool = True, cones: int = 3, reach: float = 0.018, start: float = -2.2, bowed: bool = True) -> np.ndarray:
    """A wreath without its bow, r from its middle to the wire its sprigs are bound to. bulbs: at which angles (rising, within one turn from `start`); bulb is called with number, place and way of each as its
    glass begins. The string goes once round the bough from every bulb to the next. Gives back where it comes out below, against the wall."""
    deep = 0.85 * thick
    turn = lambda a: (np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]))
    a = np.linspace(0, 2 * math.pi, (28 if r > 0.2 else 24) + 1 if fine else 13)
    line = np.stack([r * np.cos(a), np.full(len(a), -deep), r * np.sin(a)], -1)
    end = np.array([r * math.cos(start), -0.006, r * math.sin(start)])
    if not fine:
        m.tube(line, thick * 1.1, "needles", 4, (0.36, 0.38, 0.33, 0), caps=False)
        for k in range(12):
            out, along = turn(k / 12 * 2 * math.pi)
            twig(m, out * r - (0, deep + 0.4 * thick + 0.004 * (k % 4), 0) - along * 0.05, along + out * (0.5 if k % 2 else -0.4), np.array([0, -1.0, 0]), 0.2 * (0.4 + 2.4 * r), LEAF, rng, "middle", bends=1, wide=1.3)
        return end
    # What it is bound on: two rings of green wire, cramps across them.
    wire = srgb("#2c3a2c", "metal")
    for q in (r - 0.42 * thick, r + 0.42 * thick):
        b = a[:: 2 if q < r else 1]
        m.tube(np.stack([q * np.cos(b), np.full(len(b), -0.004), q * np.sin(b)], -1), 0.0016, "metal", 3, wire, caps=False)
    for k in range(6):
        out, _ = turn(k / 6 * 2 * math.pi + 0.2)
        m.tube([out * (r - 0.42 * thick) - (0, 0.004, 0), out * r - (0, deep * 0.55, 0), out * (r + 0.42 * thick) - (0, 0.004, 0)], 0.0013, "metal", 3, wire, caps=False)
    bough(m, line, thick, rng, tint, np.array([0, 1.0, 0]), True, 1.28 if r > 0.21 else 1.45, 0.205 * r**0.35 * thick / 0.055, -0.002, 5, 0.4)
    place = lambda t, f, rho: turn(t)[0] * (r + rho * math.sin(f)) - np.array([0, deep + rho * math.cos(f), 0])
    way = lambda t, f: turn(t)[0] * math.sin(f) - np.array([0, math.cos(f), 0])
    if len(bulbs):
        rho = lambda f, near=1.0: thick * (0.64 + 0.06 * math.cos(f) + 0.24 * near)  # drawn tight round it, and up among the needles where a bulb is
        lean = [(0.0, 0.95, -0.6, 1.25, 0.3, -1.05, 0.62)[i % 7] + rng.uniform(-0.15, 0.15) for i in range(len(bulbs))]
        if bowed:  # nothing behind the bow
            lean = [math.copysign(1.25, q if abs(q) > 0.4 else 1.0) if abs((t + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) * r < 0.075 else q for q, t in zip(lean, bulbs, strict=True)]
        legs = [(start, math.pi, bulbs[0], lean[0] + 2 * math.pi)] + [(t0, f0, t1, f1 + 2 * math.pi * (i % 2)) for i, (t0, t1, f0, f1) in enumerate(zip(bulbs, bulbs[1:], lean, lean[1:], strict=False))]
        path = [end]
        for t0, f0, t1, f1 in legs:
            f, much = f0, [0.0]
            if f1 - f0 > 3:
                while f < f1 - 0.05:
                    f += 0.52 if math.cos(f) > -0.2 else 1.3
                    much.append(min(1.0, (f - f0) / (f1 - f0)))
            else:
                much = [0.0, 0.14, 0.5, 0.86]
            for u in much:
                if u < 1 - 1e-6:
                    f = f0 + (f1 - f0) * u
                    path.append(place(t0 + (t1 - t0) * u, f, rho(f, max(0.0, 1 - min(u if len(path) > 6 else 1, 1 - u) / 0.15))))
        path.append(place(bulbs[-1], lean[-1], rho(lean[-1])))
        twisted(m, np.array(path), 0.0021)
        for i, (t, f) in enumerate(zip(bulbs, lean, strict=True)):
            q, go = place(t, f, rho(f)), unit(way(t, f) + turn(t)[1] * rng.normal(0, 0.28) + (0, 0, rng.normal(0, 0.1)))
            husk(m, q, go, sides=5)
            if bulb:
                bulb(i, q + go * reach, go)
    away = lambda t: not bowed or abs((t + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) * r > 0.11
    if red:
        many = 5 if r > 0.2 else 4
        for k in range(many):
            t = 2 * math.pi * (k + rng.uniform(0.2, 0.7)) / many - 1.2
            if away(t):
                f = rng.uniform(-0.7, 0.8)
                berries(m, place(t, f, 0.75 * thick), way(t, f) + turn(t)[1] * 0.3, rng, 4 if k % 2 else 3, 0.0066 if r > 0.2 else 0.0054, reach=0.62 * thick + 0.008)
    for k in range(cones):
        t = 2 * math.pi * (k + 0.5) / max(cones, 1) + 0.5 + rng.uniform(-0.3, 0.3)
        if away(t):
            f = rng.uniform(-0.45, 0.6)
            go = way(t, f) + turn(t)[1] * rng.uniform(-0.9, 0.9)
            cone(m, place(t, f, 0.72 * thick), go, rng, 0.048 if r > 0.2 else 0.036)
    return end


__all__ = ["GREEN", "LEAF", "Skin", "band", "berries", "bough", "bow", "boxed", "cone", "dim", "husk", "lead", "leaf", "plugged", "ring", "smoothed", "twig", "twisted", "unit"]
