"""What somebody put down in a yard or on a step a minute ago: at least one thing for each house, told in docs/STORIES.md. Nobody is ever seen, nothing explains itself.

What belongs on a step or on a wall is built in its house's own axes and stands on that step: such an asset (named HOUSE_step, HOUSE_porch, HOUSE_door) goes to lot place x 0, z -DOOR, yaw 0,
where the ground is level with the house's.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from shape import (
    Array,
    Asset,
    Coat,
    Field,
    Fine,
    Sculpt,
    Vec,
    both,
    clay,
    either,
    grown,
    lay,
    np,
    plain,
    rgb,
    settled,
    snowed,
)
from things import drift, heap, wire

DOOR = 0.5
GREEN_WIRE = "#16301c"
COLORS = ("red", "blue", "green", "orange", "amber")
Tint = tuple[float, ...]


def slab(m: Fine, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint, far: bool) -> None:
    """A box, its edges taken off near by."""
    if far or r <= 0:
        m.box(lo, hi, mat, tint)
    else:
        m.bevel_box(lo, hi, r, mat, tint)


def sheet(m: Fine, fn: Callable[[Array, Array], Array], nu: int, nv: int, mat: str, tint: Tint, back: Tint | None = None) -> None:
    """Cloth or paper, seen from both sides."""
    m.grid(fn, nu, nv, mat, tint)
    m.grid(lambda u, v: fn(1 - u, v) - (0, 0, 0.0015), nu, nv, mat, back or tint)


def bar(m: Fine, a: Vec, b: Vec, r: float, mat: str, tint: Tint, far: bool, n: int = 7) -> None:
    m.tube([a, b], r, mat, 3 if far else n, tint, caps=not far)


def carton(m: Fine, size: Vec, tint: Tint, far: bool, open_: bool = True, flaps: Sequence[float] = (0.7, 0.3, -0.5, 0.9), deep: float = 0.02) -> None:
    """A cardboard box standing on its frame's floor; flaps: how far each hangs, front, right, back, left."""
    w, d, h = size[0] / 2, size[1] / 2, size[2]
    dark = tuple(v * 0.62 for v in tint[:3]) + (tint[3],)
    c = [(-w, -d), (w, -d), (w, d), (-w, d)]
    for p, q in zip(c, c[1:] + c[:1]):
        s = [(*p, 0), (*q, 0), (*q, h), (*p, h)]
        m.poly(s, "paper", tint)
        if open_:
            m.poly([(x * 0.985, y * 0.985, z) for x, y, z in s][::-1], "paper", dark)
    if not open_:
        m.poly([(*p, h) for p in c], "paper", tint)
        return
    m.poly([(*p, deep) for p in c], "paper", dark)
    for p, q, o, drop, long in zip(c, c[1:] + c[:1], ((0, -1), (1, 0), (0, 1), (-1, 0)), flaps, (d, w, d, w)):
        a, b = np.array((*p, h)), np.array((*q, h))
        t = np.array([o[0], o[1], -drop]) / np.hypot(1, drop) * min(long, 0.24)
        m.poly([tuple(x) for x in (a + t, b + t, b, a)], "paper", tint)
        m.poly([tuple(x - np.array((0, 0, 0.003))) for x in (a, b, b + t, a + t)], "paper", dark)


def strung(a: Asset, path: Array, at: Sequence[float], kind: str, rng: np.random.Generator, string: int = 0, blink: int = 0, dead: Sequence[int] = (), skip: Callable[[Array], bool] = lambda q: False, up: float = 0.5,
           mix: Sequence[str] = COLORS) -> None:
    """Sockets and bulbs along a cord, every which way."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    size = {"c9": (0.0105, 0.0125, 0.034), "c7": (0.0085, 0.010, 0.026), "mini": (0.0035, 0.0045, 0.02)}[kind]
    for i, s in enumerate(at):
        q = np.array([np.interp(s, run, path[:, k]) for k in range(3)])
        if skip(q):
            continue
        d = rng.normal(0, 1, 3) + (0, 0, up)
        d /= np.linalg.norm(d)
        a.near.tube([q - d * 0.004, q + d * size[2]], [size[0], size[1]], "plastic", 5, plain("#173a22"), caps=False)
        a.bulb(kind, mix[i % len(mix)], tuple(q + d * size[2] * 0.95), tuple(d), string, dead=i in dead, blink=blink)


def dusting(m: Fine, lo: tuple[float, float], hi: tuple[float, float], z: float, thick: float, far: bool, seed: int = 0) -> None:
    """The snow of the last hour on something flat."""
    m.snow([(lo[0], lo[1], z), (hi[0], lo[1], z), (hi[0], hi[1], z), (lo[0], hi[1], z)], thick, 0.004, 0.5 if far else max(0.05, min(hi[0] - lo[0], hi[1] - lo[1]) / 4), thick * 0.12, seed)


# --- show: untangling
def show_chair() -> Asset:
    """An aluminium lawn chair with plaid webbing, dragged out in December: the last string lies on it in a knot, plugged in to find the dead one. The flask is open, the cup steams."""
    a = Asset("show_chair")
    rng = np.random.default_rng(31)
    pts = []
    for i in range(64):  # A knot, sagging into the seat, higher in the middle.
        t, r = i * 2.3 + rng.normal(0, 0.6), rng.uniform(0.03, 0.21)
        pts.append((r * np.cos(t), r * np.sin(t) * 0.85 - 0.02, 0.42 + 0.17 * (1 - r / 0.24) * rng.uniform(0.2, 1)))
    pts += [(0.2, -0.16, 0.44), (0.26, -0.26, 0.36), (0.25, -0.33, 0.12), (0.34, -0.42, 0.02), (0.6, -0.5, 0.015), (0.78, -0.36, 0.015), (0.62, -0.26, 0.02), (0.55, -0.46, 0.02), (0.9, -0.62, 0.015), (1.25, -0.5, 0.012)]
    path = clay.smooth(pts, 420)

    def draw(m: Fine, far: bool) -> None:
        tin, n = (0.78, 0.78, 0.8, 0.1), 3 if far else 7
        for s in (-1, 1):
            x = s * 0.27
            for p in ([(x, -0.27, -0.06), (x, -0.25, 0.39), (x, 0.2, 0.37), (x, 0.36, 0.88)], [(x, 0.3, -0.06), (x, 0.1, 0.38)], [(x, -0.25, 0.39), (x, -0.22, 0.6), (x, 0.24, 0.6)]):
                m.tube(p if far else clay.smooth(p, 9), 0.0125, "metal", n, tin, caps=False)
            slab(m, (x - 0.026, -0.23, 0.605), (x + 0.026, 0.2, 0.625), 0.006, "plastic", plain("#d2cdbf"), far)
        for p, q in (((-0.27, -0.25, 0.39), (0.27, -0.25, 0.39)), ((-0.27, 0.36, 0.88), (0.27, 0.36, 0.88)), ((-0.27, -0.27, -0.0), (0.27, -0.27, 0.0)), ((-0.27, 0.27, 0.02), (0.27, 0.27, 0.02))):
            bar(m, p, q, 0.012, "metal", tin, far)
        # The webbing, over and under.
        green, white = plain("#2e6a45", "cloth_plain"), plain("#c8c4b4", "cloth_plain")
        low = lambda y: 0.385 - 0.03 * np.sin(np.clip((y + 0.25) / 0.45, 0, 1) * np.pi)
        for i, x in enumerate(np.linspace(-0.2, 0.2, 5)):
            for k, (y0, y1) in enumerate(((-0.25, 0.2), (0.2, 0.36))):
                def web(u: Array, v: Array, x: float = x, y0: float = y0, y1: float = y1, k: int = k, i: int = i) -> Array:
                    y = y0 + (y1 - y0) * v
                    z = low(y) if k == 0 else 0.37 + 0.51 * v
                    over = 0.004 * np.cos(np.pi * (v * 6 + i))
                    return np.stack([x - 0.027 + 0.054 * u, y - over * k, z + over * (1 - k)], -1)
                sheet(m, web, 1, 1 if far else 6, "cloth_plain", white if i % 2 else green)
        for j, v in enumerate((0.08, 0.3, 0.52, 0.74, 0.95, 1.2, 1.42, 1.64, 1.86)):
            if far and j % 2:
                continue
            y, z = (-0.25 + 0.45 * v, low(-0.25 + 0.45 * v)) if v < 1 else (0.2 + 0.16 * (v - 1), 0.37 + 0.51 * (v - 1))
            e = np.array((0, 0.026, 0.0)) if v < 1 else np.array((0, 0.0078, 0.025))
            q = np.array([(-0.27, y, z), (0.27, y, z)])
            for o, w in ((0.003, 1), (-0.003, -1)):
                f = np.array((0, 0, o)) if v < 1 else np.array((0, -o, 0))
                m.poly([tuple(p) for p in np.array([q[0] - e + f, q[1] - e + f, q[1] + e + f, q[0] + e + f])[::w]], "cloth_plain", green if j % 2 else white)
        m.tube(path[:: 9 if far else 1], 0.005 if far else 0.0034, "rubber", 3 if far else 4, plain(GREEN_WIRE, "rubber"), caps=False)
        # The tester on the arm: a grey box, its probe still in a socket.
        slab(m, (0.236, -0.16, 0.626), (0.304, -0.04, 0.666), 0.007, "plastic", plain("#c7b98e"), far)
        if not far:
            m.box((0.247, -0.15, 0.6665), (0.293, -0.115, 0.668), "paper", plain("#3a3630", "paper"), skip="b")
            wire(m, [(0.27, -0.16, 0.645), (0.24, -0.24, 0.6), (0.16, -0.2, 0.52), (0.1, -0.12, 0.55)], 0.0025, far, "#8d1c18", 14, 4)
            # The flask, its cup beside it on the snow.
            m.lathe([(0.045, -0.04), (0.046, 0.2), (0.04, 0.23), (0.03, 0.245), (0.03, 0.27), (0, 0.27)], "metal", 12, (-0.44, -0.2, 0), plain("#27503c", "metal"))
            m.lathe([(0.0465, 0.06), (0.047, 0.075), (0.047, 0.12), (0.0465, 0.135)], "metal", 12, (-0.44, -0.2, 0), plain("#b9b3a2", "metal"))
            m.lathe([(0.026, 0.0), (0.034, 0.055), (0.031, 0.055), (0.025, 0.035)], "plastic", 10, (-0.33, -0.33, 0.0), plain("#c9c2b0"))
            m.add(np.array([(-0.33 + 0.029 * np.cos(t), -0.33 + 0.029 * np.sin(t), 0.045) for t in np.arange(10) / 10 * 2 * np.pi]), [range(10)], "plastic", plain("#23140c"))
            dusting(m, (-0.27, 0.345), (0.27, 0.375), 0.885, 0.018, far)
            for i, (x, y) in enumerate(((-0.27, -0.27), (0.27, -0.27), (-0.27, 0.3), (0.27, 0.3))):
                heap(m, (x, y, -0.02), 0.07, 0.045, far, i + 4, n=8)
        wire(m, [(0.9, -0.62, 0.012), (1.25, -0.5, 0.012), (1.5, -0.2, 0.012), (1.7, 0.4, 0.006), (1.8, 1.2, -0.02)], 0.0055, far, "#c25a1c", 20, 5)
    both(a, draw)
    run = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    strung(a, path, np.linspace(0.4, run - 0.5, 34), "c7", rng, 0, 2, (5, 11, 12, 21, 30))
    a.bulb("mini", "red", (0.27, -0.062, 0.664), (0, 0, 1), 1, blink=1)
    a.solid_box(-0.3, -0.3, 0.3, 0.36, 0.9)
    return a


def figure_boxes() -> Asset:
    """The cartons the plastic figures came in, each with its picture on the front: eight of them, for nine figures."""
    a = Asset("figure_boxes")
    card, ink = plain("#a4835a", "paper"), {"red": plain("#9c2620", "paper"), "white": plain("#cbc7ba", "paper"), "green": plain("#2d5a37", "paper"), "brown": plain("#6a4526", "paper"), "gold": plain("#b98a2e", "paper")}

    def disc(m: Fine, x: float, z: float, r: float, y: float, col: str, up: float = 1.0) -> None:
        t = np.arange(10) / 10 * 2 * np.pi
        m.poly([(x + r * np.cos(q), y, z + up * r * np.sin(q)) for q in t], "paper", ink[col])

    def picture(m: Fine, kind: str, w: float, d: float, h: float) -> None:
        y = -d / 2 - 0.002
        m.poly([(-w * 0.4, y, h * 0.08), (w * 0.4, y, h * 0.08), (w * 0.4, y, h * 0.92), (-w * 0.4, y, h * 0.92)], "paper", ink[{"snowman": "green", "santa": "gold"}.get(kind, "white")])
        y -= 0.002
        s = min(w * 0.75, h * 0.8)
        if kind == "santa":
            disc(m, 0, h * 0.36, s * 0.25, y, "red", 1.15)
            disc(m, 0, h * 0.62, s * 0.14, y - 0.001, "white")
            m.poly([(-s * 0.13, y - 0.002, h * 0.66), (s * 0.13, y - 0.002, h * 0.66), (s * 0.05, y - 0.002, h * 0.88)], "paper", ink["red"])
        elif kind == "snowman":
            for z, r in ((0.27, 0.22), (0.52, 0.16), (0.7, 0.11)):
                disc(m, 0, h * z, s * r, y, "white")
            m.poly([(-s * 0.1, y - 0.002, h * 0.77), (s * 0.1, y - 0.002, h * 0.77), (s * 0.1, y - 0.002, h * 0.89), (-s * 0.1, y - 0.002, h * 0.89)], "paper", ink["brown"])
        elif kind == "deer":
            disc(m, 0, h * 0.45, s * 0.25, y, "brown", 0.5)
            for x in (-0.2, -0.12, 0.12, 0.2):
                m.poly([(s * x - 0.008, y, h * 0.14), (s * x + 0.008, y, h * 0.14), (s * x + 0.008, y, h * 0.42), (s * x - 0.008, y, h * 0.42)], "paper", ink["brown"])
            m.poly([(s * 0.14, y - 0.001, h * 0.45), (s * 0.24, y - 0.001, h * 0.45), (s * 0.3, y - 0.001, h * 0.78), (s * 0.22, y - 0.001, h * 0.78)], "paper", ink["brown"])
        else:
            m.poly([(-w * 0.16, y, h * 0.12), (w * 0.16, y, h * 0.12), (w * 0.16, y, h * 0.7), (-w * 0.16, y, h * 0.7)], "paper", ink["red"])
            disc(m, 0, h * 0.8, w * 0.12, y, "gold", 1.6)

    def draw(m: Fine, far: bool) -> None:
        for k, (x, y, z, yaw, size, kind, open_) in enumerate((
            (-0.45, 0.05, -0.03, 6, (0.62, 0.5, 0.95), "santa", True), (0.2, 0.0, -0.03, -8, (0.56, 0.5, 0.9), "snowman", False), (0.2, 0.02, 0.87, 14, (0.52, 0.46, 0.4), "deer", True), (0.86, 0.12, -0.03, 10, (0.52, 0.52, 0.5), "deer", False),
                (0.88, 0.1, 0.47, -5, (0.5, 0.5, 0.52), "deer", True), (1.3, -0.35, -0.02, 38, (0.3, 0.3, 0.86), "candle", True))):
            m.push((x, y, z), yaw=yaw)
            carton(m, size, card, far, open_, ((0.7, 0.3, -0.5, 0.9), (0.2, 1.4, 0.6, -0.3))[k % 2])
            if not far:
                picture(m, kind, *size)
            elif kind in ("santa", "candle"):
                m.box((-0.12, -size[1] / 2 - 0.004, 0.2), (0.12, -size[1] / 2 - 0.001, 0.6), "paper", ink["red"], skip="k")
            m.pop()
        # One fell over, one was thrown after it; polystyrene and a bag blew out.
        for x, y, z, yaw, pitch, size, kind in ((-0.2, -0.95, 0.27, 24, 90, (0.5, 0.52, 0.8), "snowman"), (0.75, -0.85, 0.16, -50, 97, (0.3, 0.3, 0.8), "candle")):
            m.push((x, y, z), yaw=yaw, pitch=pitch)
            carton(m, size, card, far, True, (-0.4, 0.4, 0.5, 0.1))
            m.pop()
        white = plain("#dcdad2")
        if not far:
            m.push((-0.72, -0.86, 0.0), yaw=30, roll=12)
            slab(m, (-0.2, -0.13, -0.02), (0.2, 0.13, 0.05), 0.012, "plastic", white, far)
            slab(m, (-0.2, -0.13, 0.04), (-0.12, 0.13, 0.11), 0.012, "plastic", white, far)
            m.pop()
            sheet(m, lambda u, v: np.stack([0.1 + 0.42 * u, -1.5 + 0.4 * v + 0.05 * np.sin(u * 5), 0.02 + 0.05 * np.abs(np.sin(u * 7 + v * 4)) * np.sin(np.pi * v)], -1), 9, 6, "plastic", plain("#b9bec4"))
            dusting(m, (0.63, -0.12), (0.8, 0.34), 0.47, 0.02, far)
            dusting(m, (-0.42, -1.1), (0.05, -0.55), 0.53, 0.035, far, 3)
        drift(m, (0.95, 0.24), 0.2, 0.06, far, 3, 0.4, (0.35, 0.05, 0))
    both(a, draw)
    a.solid_box(-0.8, -0.25, 1.15, 0.35, 1.0)
    a.solid_box(-0.5, -1.25, 0.95, -0.55, 0.6)
    return a


# --- party: everybody is in
def boot(m: Fine, far: bool, tall: float, long: float, tint: Tint, sole: Tint, mat: str = "rubber", cuff: Tint | None = None, fat: float = 1.0) -> None:
    """One boot, its sole on z = 0, its toe toward -y, dark inside."""
    n = 4 if far else 7
    s = long / 0.29
    if tall > 0.1:
        z0 = 0.06 * s
        m.tube([(0, 0.055 * s, z0), (0, 0.045 * s, z0 + (tall - z0) * 0.35), (0, 0.05 * s, tall)] if not far else [(0, 0.05 * s, z0), (0, 0.05 * s, tall)], [0.044 * s * fat, 0.043 * s * fat, 0.053 * s * fat] if not far else 0.048 * s * fat, mat, n, tint, caps=False)
        t = np.arange(n) / n * 2 * np.pi
        m.add(np.array([(0.05 * s * fat * np.cos(q), 0.05 * s + 0.05 * s * fat * np.sin(q), tall - 0.001) for q in t]), [range(n)], "rubber", plain("#0c0b0b", "rubber"))
        if cuff and not far:
            m.tube([(0, 0.05 * s, tall - 0.035), (0, 0.05 * s, tall + 0.004)], [0.06 * s * fat, 0.06 * s * fat], "wool", n, cuff, caps=False)
    m.push((0, 0, 0), scale=(1, 1, 0.95))
    m.tube([(0, 0.105 * s, 0.048 * s), (0, 0.07 * s, 0.052 * s), (0, -0.06 * s, 0.05 * s), (0, -0.14 * s, 0.038 * s), (0, -0.178 * s, 0.03 * s)] if not far else [(0, 0.1 * s, 0.045 * s), (0, -0.17 * s, 0.035 * s)],
           np.array([0.03, 0.043 * fat, 0.046 * fat, 0.042 * fat, 0.018]) * s if not far else 0.042 * s, mat, n, tint)
    m.pop()
    if not far:
        o = [(-0.03, 0.115), (-0.045, -0.06), (-0.036, -0.155), (0.0, -0.185), (0.036, -0.155), (0.045, -0.06), (0.03, 0.115)]
        for (x0, y0), (x1, y1) in zip(o, o[1:] + o[:1]):
            m.poly([(x0 * s * fat, y0 * s, 0), (x1 * s * fat, y1 * s, 0), (x1 * s * fat, y1 * s, 0.024 * s), (x0 * s * fat, y0 * s, 0.024 * s)], "rubber", sole)
        m.poly([(x * s * fat, y * s, 0.024 * s) for x, y in o], "rubber", sole)


def party_step() -> Asset:
    """Twenty pairs of boots on both sides of the door and down the step, in the order people came: the first ones neat, the last ones kicked off. An iron scraper with a brush."""
    a = Asset("party_step")
    z = 0.352
    kinds = [(0.30, 0.31, "#4c5046", "#8a7a52", "rubber", None, 1.1), (0.26, 0.28, "#96542e", "#241a14", "cloth_plain", "#c9bda2", 1.0), (0.34, 0.27, "#3a2e3c", "#1c1a1e", "rubber", None, 0.95), (0.18, 0.19, "#b3262a", "#d6cfc0", "rubber", None, 1.1),
             (0.24, 0.30, "#8e7a54", "#2a2018", "cloth_plain", None, 1.1), (0.22, 0.27, "#c6c2ba", "#8b8982", "cloth_plain", "#5a78a6", 1.5), (0.17, 0.17, "#2f62a4", "#d8d2c4", "rubber", None, 1.1), (0.05, 0.30, "#4a2c1c", "#14100e", "cloth_plain", None, 0.95),
             (0.28, 0.26, "#7a2a48", "#1e1618", "rubber", "#b8a894", 1.0), (0.2, 0.2, "#d0a22c", "#4a3a1c", "rubber", None, 1.1), (0.27, 0.29, "#52663e", "#1d1f1a", "rubber", None, 1.05), (0.24, 0.25, "#a48fb4", "#5a5064", "cloth_plain", "#d8d4d0", 1.45)]
    left = [(-0.63 - 0.24 * i, -0.17 - 0.33 * j) for j in range(4) for i in range(3)]
    right = [(0.98 + 0.24 * i, -0.17 - 0.33 * j) for j in range(3) for i in range(2)]
    spots = [(x, y, z, 0.05) for x, y in (left[:6] + right[:3] + left[6:9] + right[3:5] + left[9:11])] + [(0.95, -1.28, z, 0.5), (0.36, -1.68, 0.2, 0.3), (0.68, -1.64, 0.2, 0.1), (1.0, -1.67, 0.2, 0.5)]

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(20)
        m.push((0, -DOOR, 0))
        for i, (x, y, h, loose) in enumerate(spots):
            tall, long, col, sole, mat, cuff, fat = kinds[i % len(kinds)]
            turn = 180 if rng.uniform() < 0.72 else 0  # Most were stepped out of facing the door.
            fall = loose >= 0.5
            for s in (-1, 1):
                roll = 78 * s if fall and s == 1 else rng.uniform(-3, 3)
                m.push((x + s * 0.052 + rng.normal(0, 0.008 + loose * 0.03), y + rng.normal(0, 0.012 + loose * 0.06), h + 0.012 + (0.045 if fall and s == 1 else 0)), yaw=turn + rng.normal(0, 4 + loose * 50), roll=roll)
                boot(m, far, tall, long, plain(col, mat), plain(sole, "rubber"), mat, plain(cuff, "wool") if cuff else None, fat)
                if not far and rng.uniform() < 0.45 and not fall:  # Snow that came in with them, on the instep.
                    heap(m, (0, -0.07 * long / 0.29, 0.078 * long / 0.29), (0.035, 0.055), 0.016, True, i, n=7)
                m.pop()
        # The scraper, bolted to the step's lower edge.
        iron = plain("#1d1d1f", "metal")
        m.push((-0.98, -1.66, 0.188), yaw=0)
        m.box((-0.15, -0.004, 0.0), (0.15, 0.004, 0.07), "metal", iron)
        for s in (-1, 1):
            bar(m, (s * 0.15, 0, -0.01), (s * 0.15, 0, 0.12), 0.009, "metal", iron, far, 6)
            if not far:
                t = np.linspace(-0.3, 4.4, 9)
                m.tube([(s * 0.15 + s * 0.022 * (1 - np.cos(q)), 0, 0.12 + 0.022 * np.sin(q)) for q in t], 0.006, "metal", 5, iron)
                slab(m, (s * 0.12 - 0.02, -0.06, 0.0), (s * 0.12 + 0.02, 0.06, 0.05), 0.008, "wool", plain("#6b4a28", "wool"), far)
        m.pop()
        m.pop()
    both(a, draw)
    return a


# --- blue: a quiet man on his own
def coat() -> tuple[Field, list[Coat], Field]:
    """A woman's winter coat, hung up by its collar: page axes, the collar at the origin."""
    c = Sculpt((-0.36, -1.12, -0.04), (0.36, 0.16, 0.26), 0.009)
    c.limb([(-0.17, -0.085, 0.07, 0.045), (0, 0.03, 0.07, 0.05), (0.17, -0.085, 0.07, 0.045)], 0.03)
    c.blob((0, -0.2, 0.075), (0.2, 0.2, 0.062), k=0.04)
    c.limb([(0, -0.3, 0.075, 0.1), (0, -0.62, 0.075, 0.1), (0, -1.0, 0.075, 0.1)], 0.05)
    c.block((0, -0.7, 0.07), (0.215, 0.33, 0.055), round_=0.05, k=0.08)
    for s in (-1, 1):
        c.limb([(s * 0.17, -0.1, 0.075, 0.056), (s * 0.215, -0.36, 0.085, 0.052), (s * 0.205, -0.66, 0.1, 0.05)], 0.014)
    x, y, z = (np.broadcast_to(v, c.shape) for v in c.axes())
    c.f = (c.f + 0.016 * (1 - np.abs(np.sin(x * 26 + 0.8 * np.sin(y * 5)))) * np.clip((-0.15 - y) / 0.6, 0, 1) * (z > 0.03)).astype(np.float32)
    collar = c.limb([(-0.085, 0.02, 0.1, 0.03), (-0.06, -0.06, 0.14, 0.034), (0, -0.14, 0.15, 0.024)], 0.008), c.limb([(0.085, 0.02, 0.1, 0.03), (0.06, -0.06, 0.14, 0.034), (0, -0.14, 0.15, 0.024)], 0.008)
    seam_ = lambda p: np.maximum(np.abs(p[:, 0] - 0.02) - 0.004, np.maximum(p[:, 1] + 0.13, 0.08 - p[:, 2]))
    f = c.field()
    coats = [Coat(grown(either(*collar), 0.002), "wool", rgb("#a99c86", "wool"), 0.02), Coat(seam_, "wool", rgb("#1d2b45", "wool"), 0.01, False)]
    white = settled(f, 0.032, round_=0.03, lip=0.004, steep=1.5, seed=3)
    return f, coats, white


def blue_step() -> Asset:
    """Two dishes the neighbours left on the step: one from tonight under foil and a tea towel, one snowed in for days."""
    a = Asset("blue_step")
    z = 0.47

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, 0))
        # Tonight's dish.
        m.push((-0.52, -0.62, z), yaw=14)
        foil = (0.95, 0.95, 0.98, 0)
        slab(m, (-0.19, -0.13, 0.0), (0.19, 0.13, 0.06), 0.022, "ice", plain("#b7a27a", "ice"), far)
        rng = np.random.default_rng(4)
        crumple = clay.smooth(rng.uniform(-1, 1, (12, 1)), 60)[:, 0]
        m.grid(lambda u, v: np.stack([(u - 0.5) * 0.41, (v - 0.5) * 0.29, 0.066 + 0.01 * np.interp(u * 40 + v * 17, np.arange(60), crumple) - 0.02 * (np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)) > 0.46)], -1), 3 if far else 11, 2 if far else 8, "chrome", foil, smooth=False)
        # Tea towel, checked, tied on top.
        for k, col in enumerate(("#c9c3b4", "#a8302a", "#c9c3b4", "#a8302a", "#c9c3b4")):
            m.grid(lambda u, v, k=k: np.stack([-0.075 + 0.026 * (k + u), (v - 0.5) * 0.34, 0.082 - 0.09 * np.clip(np.abs(v - 0.5) * 2 - 0.78, 0, 1) / 0.22 + 0.004 * np.sin(v * 21 + k)], -1), 1, 3 if far else 10, "cloth_plain", plain(col, "cloth_plain"))
        if not far:
            for s in (-1, 1):
                m.tube([(-0.01, 0, 0.085), (-0.01 + s * 0.05, 0.03, 0.125), (-0.01 + s * 0.1, 0.02, 0.1)], [0.012, 0.022, 0.008], "cloth_plain", 5, plain("#c9c3b4", "cloth_plain"))
            m.poly([(0.08, -0.06, 0.081), (0.165, -0.04, 0.081), (0.15, 0.02, 0.083), (0.065, 0.0, 0.083)], "paper", plain("#d8d2c2", "paper"))  # A folded note.
        m.pop()
        # Last week's: a pie dish, only its rim and the handle of a spoon out of the snow.
        m.push((-0.56, -0.24, z - 0.01), yaw=-20)
        if not far:
            m.lathe([(0.1, 0.0), (0.138, 0.05), (0.15, 0.052)], "ice", 14, tint=plain("#c08a62", "ice"))
        heap(m, (0.0, 0.0, 0.03), (0.136, 0.132), 0.085, far, 7)
        m.pop()
        m.pop()
    both(a, draw, 0)
    return a


def shovel_left() -> Asset:
    """He stopped shovelling here. The shovel stands in the snow in mid path, and over its grip hangs her blue coat, with fresh snow on its shoulders: from the road it looks like somebody."""
    a = Asset("shovel_left")
    f, coats, white = coat()

    def draw(m: Fine, far: bool) -> None:
        wood = (0.74, 0.58, 0.38, 0.3)
        m.push((0, 0, 0), pitch=11, roll=-7)
        n = 4 if far else 9
        m.tube([(0, 0, 0.18), (0, 0, 1.22)], 0.0155, "wood_raw", n, wood, caps=False)
        for s in (-1, 1):
            m.tube([(0, 0, 1.2), (s * 0.05, 0, 1.25), (s * 0.055, 0, 1.33)], 0.0095, "metal", 3 if far else 6, plain("#8c8f92", "metal"), caps=False)
        bar(m, (-0.066, 0, 1.33), (0.066, 0, 1.33), 0.015, "wood_raw", wood, far, 8)
        # The blade: curved sheet, a ribbed face, half in the snow.
        blade = lambda u, v: np.stack([(u - 0.5) * (0.46 - 0.05 * v), -0.055 * np.cos((u - 0.5) * np.pi) * (0.4 + 0.6 * v) - 0.05 * (1 - v) ** 2 + 0.006 * (np.sin(u * 44) > 0.4), -0.14 + 0.44 * v], -1)
        nu, nv = (3, 1) if far else (18, 5)
        steel, back = plain("#74797d", "metal"), plain("#4c4f52", "metal")
        m.grid(blade, nu, nv, "metal", steel)
        m.grid(lambda u, v: blade(1 - u, v) + (0, 0.003, 0), nu, nv, "metal", back)
        if not far:
            m.box((-0.205, -0.03, 0.29), (0.205, 0.0, 0.305), "metal", steel)
            m.lathe([(0.017, 0.16), (0.02, 0.18), (0.02, 0.42), (0.0165, 0.44)], "metal", 9, tint=steel)
        # Her coat, over the grip by its collar, facing the street; it has been snowed on for an hour.
        m.push((0.0, 0.085, 1.325), roll=5)
        lay(m, f, 300 if far else 2100, "wool", rgb("#4668a4", "wool"), coats, far=far)
        snowed(m, f, 70 if far else 480, white, far)
        if not far:
            for h in (-0.24, -0.4, -0.56):
                m.push((-0.035, -0.158, h), pitch=90)
                m.lathe([(0.014, -0.01), (0.015, 0.0), (0.009, 0.006), (0, 0.006)], "plastic", 9, tint=plain("#16233c"))
                m.pop()
        m.pop()
        m.pop()
        # His gloves, dropped.
        for x, y, turn in ((-0.42, -0.2, 40), (-0.52, -0.02, 110)):
            m.push((x, y, 0.012), yaw=turn)
            t = plain("#7a5630", "cloth_plain")
            m.tube([(0, 0.09, 0.022), (0, 0.03, 0.02), (0, -0.04, 0.022)], [0.036, 0.03, 0.04], "cloth_plain", 4 if far else 7, t)
            if not far:
                for k in range(4):
                    m.tube([(-0.03 + 0.02 * k, -0.04, 0.022), (-0.036 + 0.024 * k, -0.085, 0.022), (-0.036 + 0.024 * k, -0.12 - 0.01 * (k in (1, 2)), 0.012)], [0.012, 0.011, 0.008], "cloth_plain", 5, t)
                m.tube([(0.03, 0.01, 0.02), (0.062, -0.02, 0.016), (0.07, -0.05, 0.012)], [0.014, 0.012, 0.009], "cloth_plain", 5, t)
            m.pop()
        # What was thrown up beside the path, clods and all.
        rng = np.random.default_rng(9)
        for i, (x, y, r, tall) in enumerate(((0.62, 0.38, 0.46, 0.26), (1.12, 0.5, 0.5, 0.2), (0.22, 0.52, 0.34, 0.15), (1.62, 0.52, 0.42, 0.13))):
            heap(m, (x, y, -0.05), (r, r * 0.7), tall, far, i + 11, 0.8, 0 if far else 22)
        for i in range(3 if far else 13):
            x, y = rng.uniform(0.0, 1.8), rng.uniform(0.05, 0.75)
            heap(m, (x, y, rng.uniform(-0.02, 0.1)), rng.uniform(0.04, 0.1), rng.uniform(0.05, 0.09), True, i, 0.7, 7)
        heap(m, (0.0, -0.06, -0.03), (0.27, 0.12), 0.075, far, 5)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.14, 1.3)
    return a


ASSETS: list[Callable[[], Asset]] = [show_chair, figure_boxes, party_step, blue_step, shovel_left]
