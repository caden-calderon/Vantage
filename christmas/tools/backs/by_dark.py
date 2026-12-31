"""Behind the house nobody is in: her walk. A white rope at the height of a hand goes from the kitchen step to her greenhouse and on into the trees, as the tape does along the hall indoors; on its posts small painted signs, a bird, a tree, a bench to rest on, and on the back of each, for the
way home, the house with the red roof. Panes white with frost, on each of them the flower off her cup, in the paint that glows. In the greenhouse sixteen pots of dead things and one clean ring: he fetched the last living one tonight. No light of its own. Axes and helpers: by_ladder.py.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from by_grandmother import beam
from by_ladder import crumbs, over, rim
from kit import Mesh, Tint
from shape import Array, Asset, Fine, Vec, both, clay, np, plain
from things import heap, icicle, ridge

sys.path.append(str(Path(__file__).resolve().parents[1] / "dark"))
from dacut import cut

HOUSE = (-3.0, -14.4)
"""The greenhouse's middle."""
HX, HY, SILL, EAVE, RIDGE, FLOOR = 1.25, 1.75, 0.74, 1.72, 2.42, 0.07
DOOR = 0.42
"""Half the doorway; its top is where the rafters begin."""
WHITE: Tint = (0.50, 0.50, 0.49, 0.2)
ROPE = plain("#d8d2c0", "cloth_plain")
CARD, BLACK, RED, BLUE, GREEN = plain("#d8d3c4", "paint"), plain("#1b1a1c", "paint"), plain("#a82c22", "paint"), plain("#2f5f93", "paint"), plain("#3f6e44", "paint")
LUMINOUS = plain("#c3ccb0", "paint")
GLOWS: list[tuple[Array, float]] = []
"""Where a flower is that glows, and how large: for back_dark_glow."""


class Brush:
    """Paints on something flat at y 0 that faces -y: everything later lies over everything earlier (as tools/dark/dacards.py, his hand)."""

    def __init__(self, m: Mesh, k: float = 1.0, mat: str = "paint") -> None:
        self.m, self.k, self.y, self.mat = m, k, -0.0012, mat

    def fill(self, points: Sequence[tuple[float, float]], tint: Tint) -> None:
        self.y -= 0.0004
        q = np.array(points) * self.k
        turn = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        self.m.poly([(x, self.y, z) for x, z in (q if turn > 0 else q[::-1])], self.mat, tint)

    def line(self, points: Sequence[tuple[float, float]], w: float = 0.0048, tint: Tint = BLACK, shut: bool = False) -> None:
        self.y -= 0.0004
        q = np.array(points, float) * self.k
        if shut:
            q = np.vstack([q, q[:1]])
        d = np.gradient(q, axis=0)
        if shut:
            d[0] = d[-1] = q[1] - q[-2]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n, c = np.c_[-d[:, 1], d[:, 0]] * w * self.k / 2, len(q)
        v = np.vstack([q + n, q - n])
        self.m.add(np.c_[v[:, 0], np.full(2 * c, self.y), v[:, 1]], [(i, c + i, c + i + 1, i + 1) for i in range(c - 1)], self.mat, tint)


def oval(cx: float, cz: float, rx: float, rz: float, n: int = 14, a: float = 0, b: float = 360) -> list[tuple[float, float]]:
    t = np.radians(np.linspace(a, b, n + (b - a < 360), endpoint=b - a < 360))
    return [(cx + rx * math.cos(q), cz + rz * math.sin(q)) for q in t]


def bloom(b: Brush, tint: Tint = LUMINOUS) -> None:
    """The flower on her cup: five petals round a gap."""
    for i in range(5):
        q = math.radians(90 + 72 * i)
        b.fill(oval(0.0135 * math.cos(q), 0.0135 * math.sin(q), 0.0098, 0.0098, 10), tint)


def small_house(b: Brush) -> None:
    b.fill([(-0.036, -0.04), (0.036, -0.04), (0.036, 0.006), (-0.036, 0.006)], plain("#e4e0d4", "paint"))
    b.fill([(-0.046, 0.006), (0.046, 0.006), (0, 0.046)], RED)
    b.line([(-0.036, 0.006), (-0.036, -0.04), (0.036, -0.04), (0.036, 0.006)], 0.005)
    b.line([(-0.046, 0.006), (0.046, 0.006), (0, 0.046)], 0.005, shut=True)
    b.fill([(-0.008, -0.04), (0.010, -0.04), (0.010, -0.012), (-0.008, -0.012)], BLUE)


def bird(b: Brush) -> None:
    b.line([(-0.05, -0.034), (0.05, -0.030)], 0.006, plain("#6a4a2c", "paint"))
    b.fill([(-0.044, 0.016), (-0.018, 0.000), (0.004, -0.022), (0.026, -0.018), (0.036, 0.002), (0.030, 0.016), (0.034, 0.028), (0.022, 0.040), (0.008, 0.034), (0.002, 0.020), (-0.018, 0.016)], RED)
    b.fill([(-0.020, 0.012), (0.006, 0.014), (0.014, -0.004), (-0.002, -0.014)], plain("#7a1e18", "paint"))
    b.fill([(0.031, 0.030), (0.046, 0.024), (0.031, 0.021)], plain("#c8902c", "paint"))
    b.fill(oval(0.022, 0.029, 0.0032, 0.0032, 8), BLACK)
    for x in (0.010, 0.018):
        b.line([(x, -0.020), (x + 0.002, -0.031)], 0.003)


def tree(b: Brush) -> None:
    b.line([(0, -0.052), (0.0, -0.02)], 0.011, plain("#6a4a2c", "paint"))
    for z, w in ((-0.034, 0.042), (-0.010, 0.034), (0.014, 0.025)):
        b.fill([(-w, z), (w, z), (0, z + 0.040)], GREEN)
        b.line([(-w, z), (w, z), (0, z + 0.040)], 0.0038, shut=True)


def bench(b: Brush) -> None:
    ochre = plain("#b98a48", "paint")
    for x in (-0.036, 0.036):
        b.line([(x, -0.040), (x, 0.030)], 0.006)
    for z in (0.024, 0.008):
        b.fill([(-0.046, z - 0.005), (0.046, z - 0.005), (0.046, z + 0.005), (-0.046, z + 0.005)], ochre)
    b.fill([(-0.050, -0.015), (0.050, -0.015), (0.050, -0.006), (-0.050, -0.006)], ochre)
    b.line([(-0.050, -0.015), (0.050, -0.015), (0.050, -0.006), (-0.050, -0.006)], 0.0032, shut=True)


# --- The rope
def post(m: Fine, x: float, y: float, z: float, far: bool, seed: int, tall: float = 0.95, snow: bool = True) -> None:
    """White, square, its head cut round; a hole at 0.86 for the rope."""
    m.push((x, y, z), yaw=7 * math.sin(seed * 2.1), pitch=1.6 * math.sin(seed * 1.3), roll=1.8 * math.cos(seed * 1.7))
    beam(m, (0, 0, -0.3), (0, 0, tall - 0.02), 0.058, 0.058, far, WHITE, (0, 1, 0), "trim")
    if not far:
        m.lathe([(0.030, tall - 0.022), (0.029, tall - 0.008), (0.018, tall + 0.004), (0.0004, tall + 0.007)], "trim", 10, tint=WHITE)
        rim(m, (0, 0), 0.055, 0.06, 0.12, far, seed, 14)
        if snow:
            heap(m, (0.002, 0, tall), 0.034, 0.045, far, seed, 0.8, 11)
    m.pop()


def on_post(m: Mesh, x: float, y: float, z: float, seed: int) -> None:
    """Two frames: that of a post (see `post`), and in it the front of it, under the rope."""
    m.push((x, y, z), yaw=7 * math.sin(seed * 2.1), pitch=1.6 * math.sin(seed * 1.3), roll=1.8 * math.cos(seed * 1.7))
    m.push((0, -0.0294, 0.745))


def rope(m: Fine, a: Vec, b: Vec, sag: float, far: bool, snow: bool, seed: int = 0) -> None:
    """Cotton, as thick as a finger, laid of three strands."""
    n = 5 if far else 14
    t = np.linspace(0, 1, n)
    p = np.asarray(a, float) + t[:, None] * (np.asarray(b, float) - np.asarray(a, float))
    p[:, 2] -= sag * 4 * t * (1 - t)
    m.tube(p, 0.0085 if not far else 0.012, "cloth_plain", 4 if far else 7, ROPE, caps=False)
    if snow and not far:
        rng = np.random.default_rng(seed)
        u = 0.06
        while u < 0.90:  # in lengths, as wind has shaken some of it off
            w = float(rng.uniform(0.10, 0.34))
            s = np.linspace(u, min(u + w, 0.95), 5)
            q = np.stack([np.interp(s, t, p[:, k]) for k in range(3)], -1) + (0, 0, 0.0065)
            ridge(m, q, 0.019, 0.022, far, seed + int(100 * u))
            u += w + float(rng.uniform(0.02, 0.12))


def knot(m: Fine, at: Vec, far: bool) -> None:
    if far:
        return
    x, y, z = at
    for k in range(2):
        m.tube([(x + (0.013 + 0.004 * k) * math.cos(q), y + 0.007 * math.sin(2 * q + k), z + 0.014 * math.sin(q)) for q in np.linspace(0, 2 * np.pi, 13)], 0.0085, "cloth_plain", 7, ROPE, caps=False)


def sign(m: Fine, z: float, front: Callable[[Brush], None], far: bool) -> None:
    """A round-cornered plate of tin on an iron stalk, painted on both sides. In the post's frame: its front to -y, to whoever comes from the house."""
    iron = plain("#4a4c4e", "metal")
    m.tube([(0, 0.0, 0.93), (0, 0.0, z - 0.06)], 0.006, "metal", 4 if far else 9, iron, caps=False)
    w, h, r = 0.092, 0.092, 0.018
    q = [(x + r * math.cos(a), zz + r * math.sin(a)) for x, zz, a0 in ((w - r, h - r, 0), (-w + r, h - r, 90), (-w + r, -h + r, 180), (w - r, -h + r, 270)) for a in np.radians([a0, a0 + 30, a0 + 60, a0 + 90])]
    n = len(q)
    m.push((0, 0, z))
    m.add(np.array([(x, y, zz) for y in (-0.009, -0.0065) for x, zz in q]), [range(n), range(n, 2 * n)[::-1], *((i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n))], "paint", CARD)
    if not far:
        m.push((0, -0.009, 0))
        front(Brush(m, 1.42))
        m.pop()
        m.push((0, -0.0065, 0), yaw=180)
        small_house(Brush(m, 1.42))
        m.pop()
        for zz in (-0.066, 0.066):  # riveted to its stalk
            for s, y in ((-1, -0.0092), (1, -0.0063)):
                m.add(np.array([(0.005 * math.cos(a), y, zz + 0.005 * math.sin(a)) for a in np.arange(8) * 0.7854])[::-s], [range(8)], "metal", iron)
        heapy = [(x, -0.0078, h) for x in np.linspace(-w + 0.012, w - 0.012, 7)]
        ridge(m, heapy, 0.016, 0.024, far, int(z * 100))
    m.pop()


NEAR = ((0.62, -9.05), (-0.45, -10.45), (-1.75, -11.65), (-2.35, -12.52))
"""Posts between the step and the greenhouse; the first hangs on to a ring by the kitchen door."""
ON = ((-1.45, -12.62), (-0.95, -15.3), (-0.75, -18.0), (-0.15, -20.8), (0.15, -23.6))


BENCH = (-0.95, -24.55)
"""What the last sign promises, at the foot of the great maple: it looks back at the house."""


def bench_frame(m: Mesh, z: float) -> None:
    m.push((0, 0, z), yaw=4, pitch=0.8, roll=-0.7)


def for_two(m: Fine, z: float, far: bool) -> None:
    """Three planks on two frames, the posts' white: a seat for two, and on its back rail two flowers, one behind each. Under a winter's snow that nobody has sat in."""
    bench_frame(m, z)
    for s in (-1, 1):
        x = s * 0.56
        beam(m, (x, -0.17, -0.2), (x, -0.17, 0.40), 0.058, 0.058, far, WHITE, (0, 1, 0), "trim")
        beam(m, (x, 0.16, -0.2), (x, 0.23, 0.86), 0.058, 0.058, far, WHITE, (0, 1, 0), "trim")
        beam(m, (x, -0.20, 0.405), (x, 0.19, 0.405), 0.045, 0.07, far, WHITE, mat="trim")
    for y in (-0.115, 0.055):
        beam(m, (-0.70, y, 0.458), (0.70, y, 0.458), 0.155, 0.034, far, WHITE, mat="trim")
    beam(m, (-0.70, 0.172, 0.755), (0.70, 0.172, 0.755), 0.028, 0.17, far, WHITE, mat="trim")
    m.snow([(-0.695, -0.19, 0.475), (0.695, -0.19, 0.475), (0.695, 0.135, 0.475), (-0.695, 0.135, 0.475)], 0.15, 0.022, 0.4 if far else 0.11, 0.013, 4)
    ridge(m, [(x, 0.174, 0.842) for x in np.linspace(-0.68, 0.68, 5 if far else 13)], 0.05, 0.075, far, 12)
    if not far:
        for x in (-0.33, 0.31):
            m.push((x, 0.1575, 0.752), roll=20 * x)
            bloom(Brush(m, 1.5))
            m.pop()
        for s in (-1, 1):
            for y in (-0.17, 0.19):
                rim(m, (s * 0.56, y), 0.05, 0.055, 0.11, far, 5 + s, 12)
    m.pop()


def back_dark_rope() -> Asset:
    """From a ring in the wall by the kitchen door to the greenhouse. No snow on it: a hand has gone along it tonight."""
    a = Asset("back_dark_rope")
    x0, z0 = NEAR[1]
    low = over("dark", x0, z0)
    at = [(x - x0, -(z - z0)) for x, z in NEAR]

    def draw(m: Fine, far: bool) -> None:
        wall = (0.70 - x0, 7.4 + z0 + 0.0, float(low(0.7 - x0, 8.4 + z0)) + 1.22)
        tops = []
        for i, (x, y) in enumerate(at):
            z = float(low(x, y))
            post(m, x, y, z, far, i + 1, snow=False)
            tops.append((x, y, z + 0.86))
        ring = plain("#5a4a40", "metal")
        m.tube([(wall[0], wall[1] - 0.05, wall[2] + 0.02), (wall[0], wall[1] + 0.03, wall[2] + 0.02)], 0.006, "metal", 4 if far else 8, ring)
        if not far:
            m.tube([(wall[0] + 0.022 * math.cos(q), wall[1] - 0.045, wall[2] + 0.022 * math.sin(q)) for q in np.linspace(0, 2 * np.pi, 17)], 0.0045, "metal", 7, ring, caps=False)
        start = (wall[0], wall[1] - 0.05, wall[2] - 0.022)
        rope(m, start, tops[0], 0.05, far, False)
        for p, q in itertools.pairwise(tops):
            rope(m, p, q, 0.075, far, False)
        for p in tops:
            knot(m, (p[0], p[1], p[2]), far)
        knot(m, start, far)
    both(a, draw, 0)
    for x, y in at:
        a.solid_circle((x, y), 0.04, 1.0)
    a.sound("back_rope", (0, 0, 0.9))
    return a


def back_dark_walk() -> Asset:
    """And on from the greenhouse into the trees: a bird, a tree, a bench, and at the last post the rest of the rope in its coil and two posts that were never set. All of it as last winter left it, snow on every length."""
    a = Asset("back_dark_walk")
    x0, z0 = ON[2]
    low = over("dark", x0, z0)
    at = [(x - x0, -(z - z0)) for x, z in ON]

    def draw(m: Fine, far: bool) -> None:
        tops = []
        for i, (x, y) in enumerate(at):
            z = float(low(x, y))
            post(m, x, y, z, far, i + 11, snow=i in (0, 4))
            if 0 < i < 4:
                m.push((x, y + 0.0, z), yaw=(0, 9, -7, 5)[i])
                sign(m, 1.16, (bird, bird, tree, bench)[i], far)
                m.pop()
            tops.append((x, y, z + 0.86))
        for i, (p, q) in enumerate(itertools.pairwise(tops)):
            rope(m, p, q, (0.10, 0.12, 0.10, 0.13)[i], far, True, i + 3)
        for p in tops:
            knot(m, p, far)
        if not far:  # and one flower to a post, for the way in the dark
            for i, (x, y) in enumerate(at):
                on_post(m, x, y, float(low(x, y)), i + 11)
                bloom(Brush(m, 1.15))
                m.pop()
                m.pop()
        x, y = BENCH[0] - x0, -(BENCH[1] - z0)
        m.push((x, y, 0))
        for_two(m, float(low(x, y)), far)
        m.pop()
        x, y = at[4]
        z = float(low(x, y))
        if not far:  # the coil, hung over the post by its own end
            for k in range(5):
                r, w = 0.135 + 0.010 * math.sin(k * 2.3), 0.5 * math.sin(k * 1.9)
                q = np.linspace(0, 2 * np.pi, 20)
                m.tube(np.stack([x + 0.045 + 0.011 * k + 0.010 * np.sin(q * 2 + k), y - 0.015 + r * 0.82 * np.sin(q + 0.1 * w), z + 0.80 - 0.155 + r * 1.15 * np.cos(q) - 0.02 * np.abs(np.sin(q))], -1), 0.0085, "cloth_plain", 5, ROPE, caps=False)
            m.tube([(x - 0.034, y, z + 0.815), (x + 0.02, y - 0.036, z + 0.822), (x + 0.10, y - 0.03, z + 0.812), (x + 0.115, y + 0.0, z + 0.80), (x + 0.10, y + 0.032, z + 0.812), (x + 0.0, y + 0.036, z + 0.82), (x - 0.034, y, z + 0.815)], 0.0085, "cloth_plain", 7, ROPE, caps=False)
            ridge(m, [(x + 0.075 + 0.0 * q, y - 0.015 + 0.10 * math.sin(q), z + 0.80 - 0.008 + 0.0 + 0.155 * (math.cos(q) - 1) * 0.6) for q in np.linspace(-0.7, 0.7, 7)], 0.075, 0.03, far, 4)
        # The two that are left, where he put them down a year ago
        for k, (dx, dy, turn) in enumerate(((0.55, 0.42, 62), (0.72, 0.36, 55))):
            u = math.radians(turn)
            c = np.array((x + dx, y + dy))
            e = np.array((math.cos(u), math.sin(u))) * 0.62
            p, q = c - e, c + e
            zp, zq = (float(low(*w)) + 0.028 for w in (p, q))
            beam(m, (*p, zp), (*q, zq), 0.058, 0.058, far, WHITE, mat="trim")
            ridge(m, [(*(p + (q - p) * t), zp + (zq - zp) * t + 0.026) for t in np.linspace(0.03, 0.97, 4 if far else 11)], 0.075, 0.075, far, k + 5)
    both(a, draw, 0)
    for x, y in at:
        a.solid_circle((x, y), 0.04, 1.0)
    x, y = BENCH[0] - x0, -(BENCH[1] - z0)
    a.solid_box(x - 0.70, y - 0.24, x + 0.70, y + 0.21, 0.9)
    cut(a.near, a.pieces)
    return a


# --- The greenhouse
RIBS = np.linspace(-HY, HY, 9)
COLD = np.array((0.86, 0.90, 0.95))
"""Hoar frost on glass, on `trim`."""
STOVE = (0.93, 1.30)
RING = (0.93, 0.62)


def pane(a: Asset, m: Fine, u0: float, u1: float, v0: float, v1: float, far: bool, seed: int, clear: float = 0.22, flower: float | None = None, wiped: tuple[float, float, float] | None = None, chalk: bool = False) -> None:
    """One sheet of glass in the plane y 0 of the current frame, u across and v up, seen from both sides. Frost has grown up it in ferns; above, for `clear` of its height, one looks through. flower: how large. wiped: a round place somebody has rubbed clear."""
    rng = np.random.default_rng(seed)
    h = v1 - v0
    tone = lambda x, z: np.clip(0.46 * (0.90 + 0.10 * np.sin(x * 23 + seed) * np.sin(z * 17 + 2 * seed)), 0, 1)

    def put(pts: Array, faces: Sequence[Sequence[int]], whole: Array) -> None:
        """Both sides of it. whole: 0.5 where the frost is thick, 0 at its rim, where the page breaks it up into grains, as it does the edge of snow; so it is snow to the page."""
        t = tone(pts[:, 0], pts[:, 1])
        for s in (1, -1):
            m.add(np.c_[pts[:, 0], np.full(len(pts), s * 0.0015), pts[:, 1]], [f[::s] if s < 0 else f for f in faces], "snow", np.c_[t, t, whole, 0 * t], pts)
    if wiped:
        cx, cz, r = wiped
        t = np.linspace(0, 2 * np.pi, 41)[:-1]
        c, s = np.cos(t), np.sin(t)
        k = np.min([np.where(c > 1e-6, (u1 - cx) / np.maximum(c, 1e-6), 9), np.where(c < -1e-6, (u0 - cx) / np.minimum(c, -1e-6), 9), np.where(s > 1e-6, (v1 - cz) / np.maximum(s, 1e-6), 9), np.where(s < -1e-6, (v0 - cz) / np.minimum(s, -1e-6), 9)], 0)
        rr = r * (1 + 0.045 * np.sin(2 * t + 1) + 0.02 * np.sin(5 * t))
        n = len(t)
        ring = np.vstack([np.c_[cx + rr * c, cz + rr * s], np.c_[cx + (rr + 0.055) * c, cz + (rr + 0.055) * s], np.c_[cx + k * c, cz + k * s]])
        corner = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        for q in corner:  # the rays nearest to a corner go into it
            j = 2 * n + int(np.argmin(np.hypot(*(ring[2 * n :] - q).T)))
            ring[j] = q
        put(ring, [(o * n + i, (o + 1) * n + i, (o + 1) * n + (i + 1) % n, o * n + (i + 1) % n) for o in range(2) for i in range(n)], np.repeat((0.0, 0.5, 0.5), n))
        a.pane.frames.append(m.frames[-1])
        a.pane.poly([(cx + 1.02 * q * math.cos(b), 0, cz + 1.02 * q * math.sin(b)) for q, b in zip(rr, t)], "glass_dark")
        a.pane.frames.pop()
        return
    top = v1 - clear * h
    n = 3 if far else 13
    x = np.linspace(u0, u1, n)
    # It has grown up the glass in two or three clumps to a pane and ends in nothing, over a hand's breadth
    q = np.linspace(0, 1, n)
    edge = top + (0 if far else 1) * clear * h * (0.40 * np.sin(q * 7.5 + seed) + 0.26 * np.sin(q * 13 + 2.3 * seed))
    edge = np.clip(edge + 0.04, v0 + 0.3 * h, v1) if clear > 0 else np.full(n, v1)
    pts = np.vstack([np.c_[x, np.full(n, v0)], np.c_[x, edge - 0.13], np.c_[x, edge]])
    put(pts, [(o * n + i, o * n + i + 1, (o + 1) * n + i + 1, (o + 1) * n + i) for o in range(2) for i in range(n - 1)], np.repeat((0.5, 0.5, 0.0 if clear > 0 else 0.5), n))
    if clear > 0:
        a.pane.frames.append(m.frames[-1])
        a.pane.poly([(u0, 0, v0 + 0.3 * h), (u1, 0, v0 + 0.3 * h), (u1, 0, v1), (u0, 0, v1)], "glass_dark")
        a.pane.frames.pop()
    if flower and not far:
        fx, fz = (u0 + u1) / 2 + float(rng.uniform(-0.03, 0.03)), v0 + h * float(rng.uniform(0.34, 0.52))
        turn = float(rng.uniform(-30, 30))
        if chalk:  # drawn round the stencil, and there he stopped
            m.push((fx, -0.0016, fz), roll=turn)
            b = Brush(m, flower)
            for i in range(5):
                q = math.radians(90 + 72 * i)
                b.line(oval(0.0135 * math.cos(q), 0.0135 * math.sin(q), 0.0098, 0.0098, 14), 0.0014, plain("#ecebe4", "paint"), shut=True)
            m.pop()
            return
        for s in (0, 180):  # painted from within; it shows through
            m.push((fx, 0, fz), yaw=s)
            m.push((0, -0.0016, 0), roll=turn if s == 0 else -turn)
            bloom(Brush(m, flower))
            GLOWS.append((m.frames[-1].copy(), flower))
            m.pop()
            m.pop()


def shed(a: Asset) -> Callable[[Fine, bool], None]:
    low = over("dark", *HOUSE)

    def draw(m: Fine, far: bool) -> None:
        if not far:
            GLOWS.clear()
        bar_ = lambda p, q, w=0.035, d=0.045, up=(0, 0, 1): beam(m, p, q, w, d, far, WHITE, up, "trim")
        # The foot: boards painted white, as high as the benches
        for s in (-1, 1):
            x = s * HX
            for y0, y1, along in ((-HY, HY, True),):
                v = [(x, y0, -0.25), (x, y1, -0.25), (x, y1, SILL), (x, y0, SILL)]
                m.poly(v if s > 0 else v[::-1], "siding", (0.5, 0.5, 0.49, 0.2))
                q = [(x - s * 0.035, y, z) for _, y, z in v]
                m.poly(q[::-1] if s > 0 else q, "planks", (0.80, 0.78, 0.74, 0.2))
                del along
            bar_((x - s * 0.017, -HY, SILL), (x - s * 0.017, HY, SILL), 0.075, 0.035)
            bar_((x - s * 0.017, -HY, EAVE), (x - s * 0.017, HY, EAVE), 0.055, 0.06)
        for y, s in ((HY, 1), (-HY, -1)):
            for x0, x1 in (((-HX, HX),) if s > 0 else ((-HX, -DOOR - 0.05), (DOOR + 0.05, HX))):
                v = [(x1, y, -0.25), (x0, y, -0.25), (x0, y, SILL), (x1, y, SILL)]
                m.poly(v if s > 0 else v[::-1], "siding", (0.5, 0.5, 0.49, 0.2))
                q = [(x, yy - s * 0.035, z) for x, yy, z in v]
                m.poly(q[::-1] if s > 0 else q, "planks", (0.80, 0.78, 0.74, 0.2))
                bar_((x0, y - s * 0.017, SILL), (x1, y - s * 0.017, SILL), 0.075, 0.035)
        # Long sides: nine ribs, eight panes in each
        slope = math.atan2(RIDGE - EAVE, HX)
        run = math.hypot(RIDGE - EAVE, HX)
        for s in (-1, 1):
            x = s * (HX - 0.017)
            for i, y in enumerate(RIBS):
                corner = i in (0, 8)
                bar_((x, y - (0.02 if i == 8 else -0.02 if i == 0 else 0), SILL), (x, y - (0.02 if i == 8 else -0.02 if i == 0 else 0), EAVE), 0.06 if corner else 0.028, 0.05, (0, 1, 0))
                beam(m, (x, y, EAVE + 0.02), (0, y, RIDGE), 0.030, 0.045, True, WHITE, mat="trim")
            for i in range(8):
                y0, y1 = RIBS[i] + 0.014, RIBS[i + 1] - 0.014
                # In a frame that looks outward
                m.push((s * (HX - 0.012), 0, 0), yaw=90 * s)
                u0, u1 = (y0, y1) if s > 0 else (-y1, -y0)
                pane(a, m, u0, u1, SILL + 0.018, EAVE - 0.03, far, 100 + i + 10 * s, (0.16, 0.24, 0.10, 0.28)[(i * 3 + s) % 4], (2.3, 2.7, 2.1, 2.5)[(i + s) % 4], None, s < 0 and i == 0)
                m.pop()
            # The roof's glass, seen from within only: grey with the snow on it
            n = 2 if far else 8
            for i in range(8 if not far else 0):
                y0, y1 = RIBS[i] + 0.015, RIBS[i + 1] - 0.015
                q = np.array([(s * (HX - 0.05), y0, EAVE + 0.035), (s * (HX - 0.05), y1, EAVE + 0.035), (s * 0.02, y1, RIDGE - 0.005), (s * 0.02, y0, RIDGE - 0.005)])
                m.poly([tuple(v) for v in (q if s > 0 else q[::-1])[::-1]], "trim", (0.30, 0.34, 0.40, 0.0))
            del n
            # Snow on it, sunk in over the stove and thin at the rim of that hollow
            nu, nv = (6, 3) if far else (30, 11)
            Y, D = np.meshgrid(np.linspace(-HY - 0.05, HY + 0.05, nu + 1), np.linspace(-0.05, 1, nv + 1))
            e = np.minimum(np.minimum(Y + HY + 0.05, HY + 0.05 - Y), (D + 0.05) * run)
            thick = 0.17 * np.sqrt(np.clip(1 - (1 - np.clip(e / 0.13, 0, 1)) ** 2, 0, 1)) * (1 + 0.07 * np.sin(3.1 * Y + s) + 0.04 * np.sin(8 * Y + 5 * D))
            if s > 0:
                away = np.hypot((Y - STOVE[1]) / 0.40, (D * run - 0.42) / 0.36) * (1 + 0.06 * np.sin(5 * np.arctan2(D * run - 0.42, Y - STOVE[1])))
                thick = thick * np.clip((away - 0.62) / 0.75, 0, 1) ** 0.7 + 0.012 * (away < 0.7)
            X, Z = HX * (1 - D), EAVE + 0.045 + (RIDGE - EAVE) * D
            X, Z = X + math.sin(slope) * thick, Z + math.cos(slope) * thick - 0.02 * (e < 1e-6)
            X[-1] = 0.0
            Z[-1] = RIDGE + 0.05 + 0.16 * np.where(np.abs(Y[-1]) > HY + 0.04, 0, 1) * (1 + 0.05 * np.sin(3.1 * Y[-1]))
            v = np.stack([s * X, Y, Z], -1).reshape(-1, 3)
            k = nu + 1
            tone = np.full(len(v), 0.5)
            m.add(v, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i)[:: s] for j in range(nv) for i in range(nu)], "snow", np.c_[tone, tone, tone, 0 * tone], np.stack([Y.ravel(), D.ravel() * run], -1), smooth=True)
            if s > 0 and not far:
                for y, long in ((1.02, 0.20), (1.16, 0.34), (1.27, 0.15), (1.40, 0.27), (1.55, 0.12)):  # what ran down from there
                    icicle(m, (HX + 0.045, y, EAVE + 0.03), long, 0.0095, 7)
        beam(m, (0, -HY - 0.02, RIDGE - 0.01), (0, HY + 0.02, RIDGE - 0.01), 0.04, 0.09, far, WHITE, mat="trim")
        # Gables: two bars beside the door or the middle pane, glass between, snow blown against it
        for y, s in ((HY, 1), (-HY, -1)):
            yy = y - s * 0.017
            bar_((-HX, yy, EAVE), (HX, yy, EAVE), 0.05, 0.055)
            for x in (-DOOR - 0.025, DOOR + 0.025):
                bar_((x, yy, SILL if s > 0 else -0.1), (x, yy, EAVE + (RIDGE - EAVE) * (1 - abs(x) / HX) - 0.02), 0.05, 0.041, (0, 1, 0))
            for q in (-1, 1):
                bar_((q * (HX - 0.01), yy, EAVE + 0.01), (0, yy, RIDGE - 0.02), 0.045, 0.05)
            m.push((0, y - s * 0.012, 0), yaw=180 if s > 0 else 0)
            for q in (-1, 1):
                u0, u1 = sorted((q * (DOOR + 0.05), q * (HX - 0.045)))
                pane(a, m, u0, u1, SILL + 0.018, EAVE - 0.028, far, 60 + q + 5 * s, 0.14, 2.6)
            if s > 0:
                # Rubbed clear at the height of her eyes: from here one sees the walk go in between the trees
                pane(a, m, -DOOR, DOOR, SILL + 0.018, EAVE - 0.028, far, 71, 0.0, None, (0.10, 1.42, 0.135) if not far else None)
            tri = [(-HX + 0.10, 0, EAVE + 0.03), (HX - 0.10, 0, EAVE + 0.03), (0, 0, RIDGE - 0.05)]
            m.poly(tri, "trim", (*COLD * 0.44, 0.0))
            m.poly([(x, 0.002, z) for x, _, z in tri[::-1]], "trim", (*COLD * 0.36, 0.0))
            m.pop()
        # The door, half glass, pushed to but not shut
        m.push((-DOOR + 0.004, -HY + 0.004, 0), yaw=68)
        w, z0, z1 = 2 * DOOR - 0.010, FLOOR + 0.02, EAVE - 0.03
        for p, q, b in (((0.03, 0, z0), (0.03, 0, z1), 0.062), ((w - 0.03, 0, z0), (w - 0.03, 0, z1), 0.062)):
            bar_(p, q, b, 0.034, (0, 1, 0))
        for z, b in ((z0 + 0.05, 0.10), (0.78, 0.085), (z1 - 0.032, 0.065)):
            beam(m, (0.06, 0, z), (w - 0.06, 0, z), 0.034, b, far, WHITE, mat="trim")
        for y, turn in ((-0.008, 1), (0.008, -1)):
            m.poly([(0.06, y, z0 + 0.1), (w - 0.06, y, z0 + 0.1), (w - 0.06, y, 0.74), (0.06, y, 0.74)][::turn], "planks", (0.80, 0.78, 0.74, 0.2))
        pane(a, m, 0.06, w - 0.06, 0.822, z1 - 0.065, far, 83, 0.2, 2.9)
        if not far:
            m.push((w - 0.032, -0.018, 0.93), pitch=90)
            m.lathe([(0.017, 0.0), (0.017, 0.003), (0.007, 0.006), (0.007, 0.026), (0.018, 0.034), (0.021, 0.046), (0.014, 0.055), (0.0004, 0.057)], "metal", 16, tint=plain("#8a7a50", "metal"))
            m.pop()
        m.pop()
        # Floor: bricks laid in sand, swept once; a board to step over
        m.poly([(-HX + 0.03, -HY + 0.03, FLOOR), (HX - 0.03, -HY + 0.03, FLOOR), (HX - 0.03, HY - 0.03, FLOOR), (-HX + 0.03, HY - 0.03, FLOOR)], "brick_old", (0.44, 0.42, 0.42, 0.3))
        beam(m, (-DOOR - 0.03, -HY + 0.01, FLOOR - 0.01), (DOOR + 0.03, -HY + 0.01, FLOOR - 0.01), 0.10, 0.05, far, (0.66, 0.62, 0.56, 0.3))
        if far:
            for s in (-1, 1):
                m.box((min(s * 0.70, s * 1.2), -1.6, SILL - 0.06), (max(s * 0.70, s * 1.2), 1.68, SILL - 0.02), "planks", (0.6, 0.55, 0.48, 0.3))
            return
        inside(m)
        # Drifted against its foot, trodden down before the door
        t = np.linspace(0, 2 * np.pi, 61)
        c, q = np.cos(t), np.sin(t)
        sx, sy = np.sign(c) * np.abs(c) ** 0.16, np.sign(q) * np.abs(q) ** 0.16
        kept = 1 - 0.93 * np.clip(1.5 - np.abs(sx * HX) / 0.42, 0, 1) * (sy < -0.8)
        rows = []
        for out, h in ((-0.02, 0.20), (0.05, 0.17), (0.17, 0.09), (0.34, 0.03), (0.55, -0.05)):
            x, y = (HX + out) * sx, (HY + out) * sy
            lump = 1 + 0.35 * np.sin(2 * t + 0.6) + 0.18 * np.sin(5 * t + 1)
            rows.append(np.stack([x, y, np.where(h > 0, h * lump * kept, h) + low(x, y)], -1))
        v = np.vstack(rows)
        m.add(v, [(i * 61 + j, (i + 1) * 61 + j, (i + 1) * 61 + j + 1, i * 61 + j + 1) for i in range(4) for j in range(60)], "snow", uv=v[:, :2], smooth=True)
    return draw


def jar(m: Fine, x: float, y: float, z: float, r: float, h: float, seed: int) -> None:
    """A clay pot, its soil frozen, what grew in it, and a white label with the flower it had."""
    rng = np.random.default_rng(seed)
    clay_ = np.array(plain("#a86a48", "concrete")[:3]) * rng.uniform(0.85, 1.1)
    m.push((x, y, z), yaw=float(rng.uniform(0, 360)))
    m.lathe([(r * 0.70, 0), (r * 0.94, h * 0.74), (r * 1.09, h * 0.76), (r * 1.10, h * 0.985), (r * 1.05, h), (r * 0.94, h * 0.9)], "concrete", 16, tint=(*clay_, 0.0))
    t = np.arange(12) / 12 * 2 * np.pi
    m.add(np.c_[r * 0.95 * np.cos(t), r * 0.95 * np.sin(t), np.full(12, h * 0.9)], [range(12)], "carpet", plain("#6a5e54", "carpet"))
    brown = ("#8a6a42", "#7a5836", "#9a7f52", "#6e5138")
    kind = seed % 4
    for i in range((6, 4, 7, 4)[kind]):
        a_ = i * 2.4 + float(rng.uniform(0, 0.6))
        c, s = math.cos(a_), math.sin(a_)
        long = float(rng.uniform(0.12, 0.27)) * (1.3 if kind == 1 else 1)
        reach = (0.55, 0.16, 0.75, 0.35)[kind] * long
        p = clay.smooth([(0.2 * r * c, 0.2 * r * s, h * 0.88), (0.5 * reach * c, 0.5 * reach * s, h * 0.9 + 0.75 * long), (reach * c, reach * s, h * 0.9 + long * (0.45 if kind == 2 else 0.95))], 5)
        m.tube(p, np.linspace(0.0030, 0.0012, 5), "paper", 3, plain(brown[(i + seed) % 4], "paper"), caps=False)
        if kind != 2 or i % 2:
            b = p[-1] if kind != 1 else p[3]
            e = np.array((c, s, -1.6)) * 0.030
            w = np.array((-s, c, 0.2)) * 0.012
            v = np.array([b, b + 0.5 * e + w, b + e, b + 0.5 * e - w])
            for f in ((0, 1, 2, 3), (3, 2, 1, 0)):
                m.add(v, [f], "paper", plain(brown[(i + seed + 1) % 4], "paper"))
    m.pop()
    side = -1 if x > 0 else 1  # its label toward the aisle
    m.push((x + side * r * 0.6, y, z + h * 0.9), yaw=-90 * side, pitch=-8)
    m.box((-0.003, 0, -0.02), (0.003, 0.0012, 0.024), "plastic", plain("#cfcbbd"), skip="b")
    m.push((0, 0, 0.041))
    m.box((-0.0155, -0.0005, -0.018), (0.0155, 0.0008, 0.018), "paper", plain("#d8d3c4", "paper"))
    b = Brush(m, 0.27)
    dye = plain(("#c8322a", "#d98fa8", "#e0c040", "#7a5aa8", "#e8e4da", "#e07a30")[seed % 6], "paint")
    b.line([(0, -0.05), (0, 0.012)], 0.007, GREEN)
    b.line([(-0.03, -0.006), (0, -0.036), (0.03, -0.006)], 0.009, GREEN)
    b.fill(oval(0, 0.024, 0.030, 0.030, 9), dye)
    b.fill(oval(0, 0.024, 0.010, 0.010, 7), plain("#b8892e", "paint"))
    m.pop()
    m.pop()


def inside(m: Fine) -> None:
    """Benches of slats along both sides, sixteen pots, one place where there was a seventeenth; a paraffin stove under that; a can, its water ice."""
    old = (0.74, 0.70, 0.64, 0.3)
    for s in (-1, 1):
        for x in (0.735, 0.865, 0.995, 1.125):
            beam(m, (s * x, -HY + 0.09, SILL - 0.03), (s * x, HY - 0.06, SILL - 0.03), 0.105, 0.022, False, old)
        for y in (-1.52, -0.5, 0.5, 1.60):
            beam(m, (s * 0.72, y, FLOOR), (s * 0.72, y, SILL - 0.041), 0.05, 0.05, False, old, (0, 1, 0))
            beam(m, (s * 0.70, y, SILL - 0.066), (s * 1.19, y, SILL - 0.066), 0.045, 0.05, False, old)
    top = SILL - 0.019
    rng = np.random.default_rng(77)
    k = 0
    for s in (-1, 1):
        ys = np.linspace(-1.42, 1.48, 9)
        for y in ys:
            if s > 0 and abs(y - RING[1]) < 0.30:
                continue
            r = float(rng.uniform(0.058, 0.088))
            jar(m, s * float(rng.uniform(0.86, 1.02)), float(y + rng.uniform(-0.05, 0.05)), top, r, r * float(rng.uniform(1.6, 1.95)), k + 3)
            k += 1
    # Where it stood until tonight: the wood damp and dark, a ring of lime, soil that was shaken off
    x0, y0, r = RING[0], RING[1], 0.082
    t = np.linspace(0, 2 * np.pi, 41)
    for g in range(4):  # only where a slat is
        lo, hi = 0.735 + 0.13 * g - 0.0515, 0.735 + 0.13 * g + 0.0515
        q = np.c_[np.clip(x0 + r * np.cos(t[:-1]), lo, hi), y0 + r * np.sin(t[:-1])]
        q = q[(x0 + r * np.cos(t[:-1]) > lo - 0.012) & (x0 + r * np.cos(t[:-1]) < hi + 0.012)]
        if len(q) > 2:
            m.add(np.c_[q, np.full(len(q), top + 0.0008)], [range(len(q))], "wood_raw", (0.24, 0.20, 0.17, 0.0))
    ring_ = np.array([(x0 + r * math.cos(q), y0 + r * math.sin(q), top + 0.0012) for q in t])
    m.tube(ring_, 0.0030, "concrete", 4, (0.86, 0.82, 0.74, 0), caps=False)
    for i in range(16):
        q, e = float(rng.uniform(0, 6.28)), float(rng.uniform(0.6, 1.9)) * r
        m.push((float(np.clip(x0 + e * math.cos(q), 0.70, 1.16)), y0 + e * math.sin(q), top + 0.001), yaw=50 * i)
        h = float(rng.uniform(0.002, 0.0055))
        m.add(np.array([(-h, -h, 0), (h, -0.8 * h, 0), (0.7 * h, h, 0), (-0.8 * h, 0.9 * h, 0), (0, 0, 1.2 * h)]), [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], "carpet", (0.12, 0.09, 0.07, 0))
        m.pop()
    m.push((x0 - 0.13, y0 - 0.16, top + 0.002), yaw=130)  # one leaf of it, green
    leaf = plain("#3f7a3c", "paint")
    v = np.array([(0, 0, 0), (0.016, -0.018, 0.005), (0.013, -0.045, 0.006), (0, -0.062, 0.001), (-0.013, -0.045, 0.006), (-0.016, -0.018, 0.005)])
    for f in ((0, 3, 2, 1), (0, 5, 4, 3)):
        m.add(v, [f[::-1]], "paint", leaf)
    m.pop()
    # The stove, on the bricks under it: a tank, a chimney of blued steel, a window of mica, out
    m.push((STOVE[0] - 0.08, STOVE[1] - 0.12, FLOOR), yaw=-120)
    blued, tank = plain("#3a3c42", "metal"), plain("#3a5a44", "paint")
    m.lathe([(0.105, 0.0), (0.112, 0.004), (0.112, 0.075), (0.104, 0.086), (0.066, 0.092)], "paint", 26, tint=tank)
    m.lathe([(0.066, 0.090), (0.064, 0.30), (0.078, 0.305), (0.080, 0.318), (0.030, 0.336), (0.0004, 0.337)], "metal", 26, tint=blued)
    m.push((0, -0.0655, 0.17), pitch=0)
    m.poly([(x, -0.0005 - 0.0, z) for x, z in oval(0, 0, 0.019, 0.027, 14)], "glass_dark", (0.6, 0.45, 0.3, 0))
    m.pop()
    m.tube(clay.smooth([(-0.067, 0, 0.285), (-0.085, 0, 0.36), (-0.04, 0, 0.44), (0.04, 0, 0.44), (0.085, 0, 0.36), (0.067, 0, 0.285)], 17), 0.0032, "metal", 7, blued)
    m.lathe([(0.013, 0.0), (0.013, 0.012), (0.0004, 0.0125)], "metal", 12, (0.075, -0.04, 0.084), plain("#a8a060", "metal"))
    m.pop()
    m.push((-0.52, 1.36, FLOOR), yaw=35)  # her can, its water a plug of ice
    zinc = plain("#a8acac", "metal")
    m.lathe([(0.100, 0.0), (0.104, 0.004), (0.104, 0.10), (0.106, 0.104), (0.104, 0.108), (0.100, 0.235), (0.104, 0.240)], "metal", 24, tint=zinc)
    m.lathe([(0.100, 0.238), (0.097, 0.20)][::-1], "metal", 24, tint=tuple(q * 0.5 for q in zinc[:3]) + (0.0,))
    m.lathe([(0.0985, 0.205), (0.05, 0.212), (0.0004, 0.216)], "ice", 24, tint=(0.8, 0.8, 0.8, 0))
    m.tube([(0, -0.10, 0.045), (0, -0.20, 0.16), (0, -0.285, 0.275)], [0.018, 0.0145, 0.012], "metal", 12, zinc, caps=False)
    m.push((0, -0.285, 0.275), pitch=52)
    m.lathe([(0.012, 0.0), (0.034, 0.028), (0.032, 0.032), (0.0004, 0.036)], "metal", 18, tint=zinc)
    m.pop()
    m.tube(clay.smooth([(0, 0.10, 0.05), (0, 0.18, 0.12), (0, 0.17, 0.25), (0, 0.05, 0.32), (0, -0.07, 0.29), (0, -0.095, 0.235)], 17), 0.0068, "metal", 9, zinc)
    m.pop()
    # Boots have brought in a little snow
    crumbs(m, np.array([(-0.1, -1.5, FLOOR), (0.08, -1.32, FLOOR), (0.24, -0.7, FLOOR), (0.45, 0.35, FLOOR), (0.38, 0.55, FLOOR)]), np.array((0.02, 0.014, 0.012, 0.016, 0.011)), 8)


def back_dark_house() -> Asset:
    """Hers: white bars, a glazed roof with a night's snow on it, sunk in over the stove; one can go in."""
    a = Asset("back_dark_house")
    both(a, shed(a), 0)
    for s in (-1, 1):
        a.solid_box(min(s * 0.70, s * HX), -HY, max(s * 0.70, s * HX), HY, 9)
        a.solid_box(min(s * (DOOR + 0.0), s * HX), -HY - 0.02, max(s * (DOOR + 0.0), s * HX), -HY + 0.04, 9)
    a.solid_box(-HX, HY - 0.04, HX, HY + 0.02, 9)
    # The door's leaf stands into the house along the left bench
    c, s = math.cos(math.radians(68)), math.sin(math.radians(68))
    w = 2 * DOOR - 0.01
    a.solid_poly([(-DOOR, -HY + 0.02), (-DOOR + w * c + 0.02, -HY + w * s), (-DOOR + w * c - 0.02, -HY + w * s + 0.02), (-DOOR - 0.03, -HY + 0.03)], 9)
    a.floor([(-0.72, -HY - 0.04), (0.72, -HY - 0.04), (0.72, HY), (-0.72, HY)], FLOOR, "concrete")
    a.sound("back_glass", (0, 0, 1.8))
    cut(a.near, a.pieces)
    return a


def back_dark_glow() -> Asset:
    """Only the flowers on its panes, as `dark_glow` indoors: at the greenhouse's own place, for the page to show when they have had light."""
    a = Asset("back_dark_glow")
    scratch = Asset("scratch")
    both(scratch, shed(scratch), 0)
    a.near, a.far = Fine(), Fine()
    for frame, k in GLOWS:
        a.near.frames.append(frame)
        b = Brush(a.near, k, "lit")
        b.y = -0.0045
        bloom(b, (0.34, 1.0, 0.46, 0.0050))
        a.near.frames.pop()
    # On along her walk: one to a post, and the two on the bench
    low, to = over("dark", *HOUSE), lambda x, z: (x - HOUSE[0], -(z - HOUSE[1]))
    for i, (x, z) in enumerate(ON):
        on_post(a.near, *to(x, z), float(low(*to(x, z))), i + 11)
        b = Brush(a.near, 1.15, "lit")
        b.y = -0.0045
        bloom(b, (0.34, 1.0, 0.46, 0.0050))
        a.near.pop()
        a.near.pop()
    x, y = to(*BENCH)
    a.near.push((x, y, 0))
    bench_frame(a.near, float(low(x, y)))
    for u in (-0.33, 0.31):
        a.near.push((u, 0.1575, 0.752), roll=20 * u)
        b = Brush(a.near, 1.5, "lit")
        b.y = -0.0045
        bloom(b, (0.34, 1.0, 0.46, 0.0050))
        a.near.pop()
    a.near.pop()
    a.near.pop()
    a.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
    return a


ASSETS: list[Callable[[], Asset]] = [back_dark_house, back_dark_glow, back_dark_rope, back_dark_walk]
