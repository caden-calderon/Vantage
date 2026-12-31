"""What somebody put down in a yard or on a step a minute ago: at least one thing for each house, told in docs/STORIES.md. Nobody is ever seen, nothing explains itself.

What belongs on a step or on a wall is built in its house's own axes and stands on that step: such an asset (named HOUSE_step, HOUSE_porch, HOUSE_door) goes to lot place x 0, z -DOOR, yaw 0,
where the ground is level with the house's.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from boots import boot, fallen, low
from card import carton, printed
from drape import shapes, throw
from lying import combed, crushed, scrap, settle, stamp, torn
from pieces import soft_box
from shape import (
    Array,
    Asset,
    Fine,
    Vec,
    both,
    clay,
    np,
    plain,
)
from things import drift, heap, wire

DOOR = 0.5
GREEN_WIRE = "#16301c"
COLORS = ("red", "blue", "green", "orange", "amber")
Tint = tuple[float, ...]


def slab(m: Fine, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint, far: bool) -> None:
    """A box, its edges taken off near by; broad ones are round."""
    if far or r <= 0:
        m.box(lo, hi, mat, tint)
    elif r > 0.0105:
        soft_box(m, lo, hi, r, mat, tint, steps=1)
    else:
        m.bevel_box(lo, hi, r, mat, tint)


def sheet(m: Fine, fn: Callable[[Array, Array], Array], nu: int, nv: int, mat: str, tint: Tint, back: Tint | None = None) -> None:
    """Cloth or paper, seen from both sides."""
    m.grid(fn, nu, nv, mat, tint)
    m.grid(lambda u, v: fn(1 - u, v) - (0, 0, 0.0015), nu, nv, mat, back or tint)


def bar(m: Fine, a: Vec, b: Vec, r: float, mat: str, tint: Tint, far: bool, n: int = 10) -> None:
    m.tube([a, b], r, mat, 3 if far else n, tint, caps=not far)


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
    if far:
        m.snow([(lo[0], lo[1], z), (hi[0], lo[1], z), (hi[0], hi[1], z), (lo[0], hi[1], z)], thick, 0.004, 0.5, thick * 0.12, seed)
        return
    # As long as the thing is, but soft at its corners, its edge standing in from the thing's own here and out over it there.
    half, mid = (np.array(hi) - lo) / 2, (np.array(hi) + lo) / 2
    ph = np.random.default_rng(seed).uniform(0, 6.28, 5)
    k = 28
    a = np.arange(k) / k * 2 * np.pi
    c, s = (np.sign(q) * np.abs(q) ** 0.45 for q in (np.cos(a), np.sin(a)))
    edge = min(thick, 0.8 * half.min())
    wob = 0.10 * np.sin(2 * a + ph[0]) + 0.10 * np.sin(5 * a + ph[1]) + 0.06 * np.sin(8 * a + ph[2])
    rows = []
    for part, high in ((0.10, -0.03), (-0.04, 0.16), (-0.03, 0.40), (0.14, 0.70), (0.45, 0.92), (1.0, 1.0)):
        q = np.maximum(half - edge * (part + wob)[:, None], 0.15 * half)
        x, y = c * q[:, 0], s * q[:, 1]
        rows.append(np.stack([mid[0] + x, mid[1] + y, z + thick * high * (1 + 0.10 * np.sin(x * 6 / half[0] + ph[3]) * (high > 0.5) + 0.08 * np.sin(y * 3 / half[1] + ph[4]) * (high > 0.5))], -1))
    rows.append(rows[-1] * (0.45, 0.45, 1) + (*(mid * 0.55), thick * 0.03))
    v = np.vstack([*rows, [(*mid, rows[-1][:, 2].mean() + thick * 0.01)]])
    n = len(rows)
    m.add(v, [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(n - 1) for i in range(k)] + [((n - 1) * k + i, (n - 1) * k + (i + 1) % k, n * k) for i in range(k)], "snow", uv=v[:, :2] + v[:, 2:], smooth=True)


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
        tin, n = (0.78, 0.78, 0.8, 0.1), 3 if far else 10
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
            m.lathe([(0.045, -0.04), (0.046, 0.2), (0.04, 0.23), (0.03, 0.245), (0.03, 0.27), (0, 0.27)], "metal", 20, (-0.44, -0.2, 0), plain("#27503c", "metal"))
            m.lathe([(0.0465, 0.06), (0.047, 0.075), (0.047, 0.12), (0.0465, 0.135)], "metal", 20, (-0.44, -0.2, 0), plain("#b9b3a2", "metal"))
            m.lathe([(0.026, 0.0), (0.034, 0.055), (0.031, 0.055), (0.025, 0.035)], "plastic", 16, (-0.33, -0.33, 0.0), plain("#c9c2b0"))
            m.add(np.array([(-0.33 + 0.029 * np.cos(t), -0.33 + 0.029 * np.sin(t), 0.045) for t in np.arange(16) / 16 * 2 * np.pi]), [range(16)], "plastic", plain("#23140c"))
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
    card, ink = plain("#a4835a", "paper"), {"red": plain("#9c2620", "paper"), "white": plain("#cbc7ba", "paper"), "green": plain("#2d5a37", "paper"), "brown": plain("#6a4526", "paper"), "gold": plain("#b98a2e", "paper"), "dark": plain("#1d1a1a", "paper"), "skin": plain("#c9966e", "paper")}

    def picture(m: Fine, kind: str, w: float, d: float, h: float) -> None:
        """What is in it, printed in four flat colours; places in shares of the picture's own height, from its middle and its foot."""
        y = [-d / 2 - 0.0016]
        s = min(w * 0.78, h * 0.80)
        if kind == "candle":
            s = h * 0.8
        foot = h * 0.5 - s * 0.5

        def shape(pts: Sequence[tuple[float, float]], col: str) -> None:
            y[0] -= 0.0005
            p = np.array(pts)
            turn = 1 if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0 else -1
            m.poly([(x * s, y[0], foot + z * s) for x, z in pts[::turn]], "paper", ink[col])

        def disc(x: float, z: float, r: float, col: str, up: float = 1.0, n: int = 14) -> None:
            shape([(x + r * np.cos(q), z + up * r * np.sin(q)) for q in np.arange(n) / n * 2 * np.pi], col)

        def flip(pts: Sequence[tuple[float, float]], col: str) -> None:
            shape(pts, col)
            shape([(-x, z) for x, z in pts[::-1]], col)
        m.poly([(-w * 0.41, y[0], h * 0.06), (w * 0.41, y[0], h * 0.06), (w * 0.41, y[0], h * 0.94), (-w * 0.41, y[0], h * 0.94)], "paper", ink[{"snowman": "green", "santa": "gold"}.get(kind, "white")])
        if kind == "santa":
            flip([(0.03, 0.02), (0.17, 0.02), (0.17, 0.09), (0.03, 0.12)], "dark")
            shape([(-0.24, 0.10), (0.24, 0.10), (0.27, 0.30), (0.20, 0.56), (-0.20, 0.56), (-0.27, 0.30)], "red")
            flip([(0.18, 0.54), (0.24, 0.28), (0.34, 0.27), (0.32, 0.44)], "red")
            flip([(0.23, 0.29), (0.24, 0.24), (0.35, 0.23), (0.345, 0.28)], "white")
            shape([(-0.25, 0.08), (0.25, 0.08), (0.25, 0.14), (-0.25, 0.14)], "white")
            shape([(-0.255, 0.26), (0.255, 0.26), (0.26, 0.32), (-0.26, 0.32)], "dark")
            shape([(-0.04, 0.255), (0.04, 0.255), (0.04, 0.325), (-0.04, 0.325)], "gold")
            disc(0, 0.66, 0.13, "skin")
            shape([(-0.15, 0.68), (-0.13, 0.52), (0, 0.40), (0.13, 0.52), (0.15, 0.68), (0.06, 0.61), (0, 0.63), (-0.06, 0.61)][::1], "white")
            shape([(-0.15, 0.73), (0.15, 0.73), (0.10, 0.88), (-0.02, 0.98), (-0.16, 0.90), (-0.04, 0.90)][:4] + [(-0.10, 0.88)], "red")
            shape([(-0.165, 0.70), (0.165, 0.70), (0.165, 0.755), (-0.165, 0.755)], "white")
            disc(0.0, 0.965, 0.035, "white", n=9)
            for x in (-0.045, 0.045):
                disc(x, 0.675, 0.012, "dark", n=6)
            disc(0, 0.645, 0.018, "red", n=7)
        elif kind == "snowman":
            for z, r in ((0.20, 0.21), (0.47, 0.16), (0.68, 0.115)):
                disc(0, z, r, "white")
            shape([(-0.12, 0.565), (0.12, 0.565), (0.12, 0.61), (-0.12, 0.61)], "red")
            shape([(0.03, 0.58), (0.09, 0.58), (0.13, 0.40), (0.07, 0.39)][::-1], "red")
            shape([(-0.16, 0.765), (0.16, 0.765), (0.16, 0.795), (-0.16, 0.795)], "dark")
            shape([(-0.095, 0.79), (0.095, 0.79), (0.085, 0.97), (-0.085, 0.97)], "dark")
            shape([(-0.094, 0.80), (0.094, 0.80), (0.093, 0.83), (-0.093, 0.83)], "red")
            for x, z in ((-0.04, 0.715), (0.04, 0.715), (0, 0.50), (0, 0.42), (0, 0.24)):
                disc(x, z, 0.014, "dark", n=7)
            shape([(0, 0.665), (0.0, 0.69), (-0.10, 0.665)], "gold")
        elif kind == "deer":
            for x, lean in ((-0.20, -0.02), (-0.13, 0.015), (0.12, -0.01), (0.19, 0.02)):
                shape([(x + lean, 0.02), (x + lean + 0.022, 0.02), (x + 0.032, 0.36), (x - 0.016, 0.36)], "brown")
            shape([(-0.25, 0.44), (-0.22, 0.34), (-0.05, 0.31), (0.14, 0.33), (0.23, 0.40), (0.24, 0.50), (0.10, 0.51), (-0.16, 0.52)], "brown")
            shape([(0.12, 0.46), (0.23, 0.40), (0.29, 0.70), (0.21, 0.72)], "brown")
            shape([(0.19, 0.68), (0.36, 0.64), (0.37, 0.685), (0.27, 0.765), (0.20, 0.755)], "brown")
            shape([(0.21, 0.735), (0.215, 0.765), (0.13, 0.775)], "brown")
            disc(0.365, 0.665, 0.016, "red", n=8)
            disc(0.275, 0.715, 0.009, "dark", n=6)
            for a, b, w_ in (((0.225, 0.75), (0.17, 0.95), 0.010), ((0.195, 0.86), (0.25, 0.96), 0.008), ((0.245, 0.75), (0.30, 0.93), 0.010), ((0.275, 0.85), (0.36, 0.91), 0.008), ((0.205, 0.82), (0.12, 0.88), 0.008)):
                shape([(a[0] - w_, a[1]), (a[0] + w_, a[1]), (b[0] + w_ * 0.4, b[1]), (b[0] - w_ * 0.4, b[1])], "brown")
            shape([(-0.245, 0.50), (-0.30, 0.55), (-0.235, 0.455)][::-1], "white")
        else:
            shape([(-0.13, 0.0), (0.13, 0.0), (0.115, 0.05), (-0.115, 0.05)], "gold")
            shape([(-0.085, 0.05), (0.085, 0.05), (0.085, 0.68), (-0.085, 0.68)], "red")
            shape([(-0.085, 0.68), (-0.085, 0.56), (-0.055, 0.50), (-0.03, 0.60), (0.01, 0.62), (0.03, 0.46), (0.06, 0.60), (0.085, 0.58), (0.085, 0.68)], "white")
            shape([(0, 0.70), (0.055, 0.79), (0.045, 0.86), (0, 0.99), (-0.045, 0.86), (-0.055, 0.79)], "gold")
            shape([(0, 0.72), (0.026, 0.78), (0, 0.88), (-0.026, 0.78)], "white")

    def draw(m: Fine, far: bool) -> None:
        first = len(m.faces)
        wet = lambda q: 0.62 + 0.38 * np.clip((q[:, 2] - 0.02) / 0.12, 0, 1)
        # The lower ones are taped shut again, as far as anybody could: they carry the next.
        for x, y, z, yaw, size, kind, open_, flaps in ((-0.47, 0.05, -0.03, 6, (0.60, 0.48, 0.95), "santa", True, (0.9, 1.6, -0.5, 0.6)), (0.2, 0.0, -0.03, -6, (0.56, 0.5, 0.9), "snowman", False, ()), (0.2, 0.02, 0.873, 12, (0.50, 0.44, 0.4), "deer", True, (0.7, 1.4, -0.8, 1.7)),
                                                       (0.83, 0.12, -0.03, 8, (0.52, 0.52, 0.5), "deer", False, ()), (0.85, 0.1, 0.473, -5, (0.5, 0.5, 0.52), "deer", True, (0.4, 0.9, 0.5, -0.9)), (1.36, -0.35, -0.02, 34, (0.3, 0.3, 0.86), "candle", True, (1.5, 0.8, 0.5, 2.0))):
            m.push((x, y, z), yaw=yaw)
            box = carton(m, size, card, far, open_, flaps, wet if z < 0.2 else None)
            if not far:
                old = len(m.faces)
                picture(m, kind, *size)
                printed(m, old, box, size[1])
            else:  # From afar a picture is its ground and one patch of colour.
                w_, h_, y_ = size[0] * 0.41, size[2], -size[1] / 2 - 0.003
                for k, (u, z0_, z1_, col) in enumerate(((w_, 0.06, 0.94, {"snowman": "green", "santa": "gold"}.get(kind, "white")), (w_ * (0.3 if kind == "candle" else 0.5), 0.25, 0.65, {"snowman": "white", "deer": "brown"}.get(kind, "red")))):
                    m.poly([(-u, y_ - 0.003 * k, h_ * z0_), (u, y_ - 0.003 * k, h_ * z0_), (u, y_ - 0.003 * k, h_ * z1_), (-u, y_ - 0.003 * k, h_ * z1_)], "paper", ink[col])
            m.pop()
        # One fell over, one was thrown after it: they lie on their backs, mouths toward the road.
        for x, y, yaw, size, kind, flaps in ((-0.2, -0.62, 24, (0.5, 0.42, 0.78), "snowman", (0.2, 0.4, -0.35, 0.1)), (0.72, -0.60, -38, (0.3, 0.3, 0.8), "candle", (0.6, 0.3, -0.2, 0.5))):
            m.push((x, y, size[1] / 2 - 0.02), yaw=yaw, pitch=90)
            carton(m, size, card, far, True, flaps)
            if not far:  # Its picture looks at the sky.
                m.push((0, 0, 0), yaw=180)
                picture(m, kind, *size)
                m.pop()
            m.pop()
        if not far:
            # Polystyrene that held a snowman, hollow where his belly was; a bag blew out and lies where it caught.
            white = plain("#dcdad2")
            m.push((-0.86, -0.72, 0.0), yaw=30, roll=8)
            soft_box(m, (-0.2, -0.13, -0.03), (0.2, 0.13, 0.035), 0.012, "plastic", white)
            for x, w in ((-0.17, 0.03), (0.02, 0.02), (0.18, 0.02)):
                soft_box(m, (x - w, -0.13, 0.02), (x + w, 0.13, 0.095), 0.010, "plastic", white, steps=1)
            m.pop()
            rng = np.random.default_rng(5)
            m.push((1.15, -1.02, 0.0), yaw=15)
            scrap(m, crushed(torn(rng, 0.44, 0.34, 0.01, 4), 7, rng, (30, 100)), "plastic", plain("#b9bec4"), plain("#a9aeb4"))
            m.pop()
            # An hour's snow, on what lies open to it; it fell into the open ones too.
            v, q = shapes(m, range(first, len(m.faces)))
            settle(m, v, q, 0.035, 0.045, 0.86, 0.05, 0.05, 11, wide=0.12)
        drift(m, (0.95, 0.24), 0.2, 0.06, far, 3, 0.4, (0.35, 0.05, 0))
        for k, (x, y, r) in enumerate(((-0.02, -1.0, (0.3, 0.36)), (0.47, -0.92, (0.3, 0.26)), (1.36, -0.35, (0.16, 0.16)))):
            drift(m, r, 0.12, 0.05, far, 40 + k, 0.6, (x, y, 0))
    both(a, draw)
    a.solid_box(-0.8, -0.22, 1.13, 0.35, 1.0)
    a.solid_circle((1.36, -0.35), 0.17, 0.86)
    return a


# --- party: everybody is in
def party_step() -> Asset:
    """Fourteen pairs of boots on both sides of the door and down the step, in the order people came: the first ones neat, the last ones kicked off. An iron scraper with a brush."""
    a = Asset("party_step")
    top, tread = 0.361, 0.186
    # Whose: what kind, colour, how tall, how large, how far its ankles have given.
    his, hers = 1.0, 0.86
    pairs = [("rubber", "#465238", 0.31, his, 0.0), ("fur", "#5d3a26", 0.235, hers, 0.0), ("pac", "#80603a", 0.25, his, 0.0), ("rubber", "#a8201f", 0.25, 0.62, 0.0), ("work", "#96602e", 0.165, his, 0.0), ("moon", "#8a7cb4", 0.215, 0.7, 0.0),
             ("cowboy", "#5c2b18", 0.31, his, 0.0), ("rubber", "#1f4f94", 0.25, 0.56, 0.0), ("fur", "#a39c92", 0.235, hers, 0.55), ("pac", "#3c4a3a", 0.25, 1.03, 0.0), ("moon", "#8d2f5c", 0.215, 0.66, 0.0), ("work", "#2a2422", 0.165, 0.97, 0.0),
             ("rubber", "#c99a1e", 0.25, 0.6, 0.4), ("cowboy", "#2c2320", 0.31, 0.9, 0.0)]
    left = [(-0.62 - 0.235 * i, -0.20 - 0.335 * j) for j in range(3) for i in range(3)]
    right = [(0.80 + 0.25 * i, -0.20 - 0.335 * j) for j in range(2) for i in range(2)]
    neat = [*left[:3], *right[:2], *left[3:5], left[6], *right[2:], left[7]]
    # Each boot: which pair, side, where, turn, fallen. The last three came late and in a hurry.
    rng = np.random.default_rng(20)
    stand = []
    for i, (x, y) in enumerate(neat):
        turn, gap = (180 if rng.uniform() < 0.7 else 0) + rng.normal(0, 3), {"moon": 0.071, "pac": 0.064}.get(pairs[i][0], 0.060) * pairs[i][3]
        for s in (-1, 1):
            stand.append((i, s, x + s * gap * (-1 if abs(turn) > 90 else 1) + rng.normal(0, 0.003), y + (0.035 if abs(turn) > 90 else -0.035) * -1 + rng.normal(0, 0.012), top, turn + rng.normal(0, 3), False))
    stand += [(11, 1, 0.93, -0.99, top, 152, False), (11, -1, 1.15, -1.06, top, 74, True), (12, 1, 0.62, -1.655, tread, -38, False), (12, -1, 0.80, -1.655, tread, 112, True), (13, -1, 0.98, -1.34, top, -160, False), (13, 1, 1.09, -1.69, tread, 86, True)]

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, 0))

        def shoe(i: int, s: int, x: float, y: float, z: float, turn: float, down: bool) -> None:
            kind, colour, tall, size, sag = pairs[i]
            m.push((x, y, z), yaw=turn, scale=(s * size, size, size))
            if far:
                m.push(roll=88 if down else 0)
                low(m, colour, "#17120f", 0.06 if down else tall)
                m.pop()
            else:
                stamp(m, fallen(kind, colour, tall) if down else boot(kind, colour, tall, sag, i in (0, 2, 6, 9, 13), near=340))
            m.pop()
        for one in stand:
            shoe(*one)
        # The scraper, bolted to the step's lower edge.
        iron = plain("#1d1d1f", "metal")
        m.push((-0.98, -1.66, tread + 0.002), yaw=0)
        m.box((-0.15, -0.004, 0.0), (0.15, 0.004, 0.07), "metal", iron)
        for s in (-1, 1):
            bar(m, (s * 0.15, 0, -0.01), (s * 0.15, 0, 0.12), 0.009, "metal", iron, far, 8)
            if not far:
                t = np.linspace(-0.3, 4.4, 9)
                m.tube([(s * 0.15 + s * 0.022 * (1 - np.cos(q)), 0, 0.12 + 0.022 * np.sin(q)) for q in t], 0.006, "metal", 6, iron)
                slab(m, (s * 0.12 - 0.02, -0.06, 0.0), (s * 0.12 + 0.02, 0.06, 0.05), 0.008, "wool", plain("#6b4a28", "wool"), far)
        m.pop()
        m.pop()
    both(a, draw)
    return a


# --- blue: a quiet man on his own
def blue_step() -> Asset:
    """Two dishes the neighbours left on the step: one from tonight under foil, wrapped in a tea towel against the cold, a note on it; one snowed in for days."""
    a = Asset("blue_step")
    z = 0.484

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, 0))
        # Tonight's: an oblong dish of blue enamel with two ears.
        m.push((-0.36, -0.74, z), yaw=14)
        n = 12 if far else 40
        t = np.arange(n + 1) / n * 2 * np.pi
        c, s_ = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.42, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.42

        def rings(rows: Sequence[tuple[float, float, float]], mat: str, tint: Tint, rough: float = 0.0, smooth: bool = True) -> None:
            """Rows of half sizes and heights, from the middle of the bottom outward, up, and in again."""
            rng = np.random.default_rng(4)
            p = []
            for x, y, h in rows:
                k = rng.normal(0, rough, (n, 3)) * min(1, x / 0.1)
                k = np.vstack([k, k[:1]])
                p.append(np.stack([x * c, y * s_, np.full(n + 1, h)], -1) + k * (1, 1, 1.4))
            v = np.vstack(p)
            j = n + 1
            m.add(v, [(i * j + q, i * j + q + 1, (i + 1) * j + q + 1, (i + 1) * j + q) for i in range(len(rows) - 1) for q in range(n)], mat, tint, v[:, :2], smooth)
        blue = plain("#33558a", "enamel")
        rings([(0.13, 0.085, 0.0), (0.15, 0.1, 0.006), (0.168, 0.117, 0.05), (0.181, 0.130, 0.054), (0.182, 0.131, 0.058), (0.172, 0.121, 0.060)], "enamel", blue)
        if not far:
            for s in (-1, 1):
                m.tube(clay.smooth([(s * 0.172, -0.045, 0.054), (s * 0.206, -0.036, 0.057), (s * 0.206, 0.036, 0.057), (s * 0.172, 0.045, 0.054)], 9), 0.0062, "enamel", 6, blue)
        # Foil pressed over it: folded down round the rim, crumpled, a little domed by what is under it.
        first = len(m.faces)
        rings([(0.187, 0.136, 0.040), (0.189, 0.138, 0.052), (0.184, 0.133, 0.0625), (0.160, 0.112, 0.0635), (0.125, 0.086, 0.074), (0.08, 0.055, 0.082), (0.035, 0.024, 0.084), (0.0, 0.0, 0.084)] if not far else [(0.187, 0.136, 0.04), (0.18, 0.13, 0.064), (0.0, 0.0, 0.082)], "chrome", (0.95, 0.95, 0.98, 0), 0.0 if far else 0.0028, smooth=False)
        # The towel, checked red, laid over one end and hanging down on both sides.
        cream, red = plain("#cbc5b6", "cloth_plain"), plain("#a8302a", "cloth_plain")
        if far:
            m.grid(lambda u, v: np.stack([-0.17 + 0.17 * u, (v - 0.5) * 0.30, 0.09 - 0.085 * (np.abs(v - 0.5) > 0.45)], -1), 1, 4, "cloth_plain", cream)
        else:
            throw(m, lambda u, v: np.stack([-0.175 + 0.20 * u + 0.03 * v, -0.235 + 0.44 * v, 0.098 + 0.004 * np.sin(u * 7 + v * 5)], -1), 10, 20, "cloth_plain", onto=range(first, len(m.faces)), hue=lambda i, j: red if i in (1, 3, 8) or j in (1, 3, 18) else cream, thick=0.004, floor=0.001, stiff=0.12,
                  seconds=1.2, seed=2)
            # The note: a card folded once, standing on the foil like a roof.
            for s in (-1, 1):
                m.push((0.095, 0.0, 0.084), yaw=78)
                p = [(-0.045, 0, 0.052), (0.045, 0, 0.052), (0.045, s * 0.032, 0.0), (-0.045, s * 0.032, 0.0)]
                for w, q in ((1, p), (-1, [(x, y - s * 0.0008, h) for x, y, h in p])):
                    m.poly(q[::w * -s], "paper", plain("#d8d2c2", "paper"))
                m.pop()
        m.pop()
        # Last week's: a pie plate, its fluted rim out of the snow, the handle of a spoon.
        m.push((-0.62, -0.30, z - 0.004), yaw=-20)
        if not far:
            t = np.arange(33) / 32 * 2 * np.pi
            flute = 1 + 0.018 * np.where(np.arange(33) % 2, 1, -1)
            v = np.vstack([np.stack([r * np.cos(t) * (flute if k > 1 else 1), r * np.sin(t) * (flute if k > 1 else 1), np.full(33, h)], -1) for k, (r, h) in enumerate(((0.09, 0.0), (0.112, 0.014), (0.142, 0.046), (0.148, 0.047), (0.124, 0.030)))])
            m.add(v, [(j * 33 + i, j * 33 + i + 1, (j + 1) * 33 + i + 1, (j + 1) * 33 + i) for j in range(4) for i in range(32)], "glaze", plain("#b07a50", "glaze"), smooth=True)
            m.tube(clay.smooth([(0.05, 0.02, 0.05), (0.13, 0.055, 0.075), (0.2, 0.085, 0.09)], 7), [0.004, 0.004, 0.0045, 0.005, 0.006, 0.0066, 0.005], "chrome", 6, (0.62, 0.62, 0.64, 0))
            first = len(m.faces)
            m.lathe([(0.134, 0.036), (0.128, 0.052), (0.10, 0.070), (0.055, 0.080), (0.0, 0.082)], "snow", 24)
            combed(m, first)
        else:
            heap(m, (0.0, 0.0, 0.0), (0.146, 0.142), 0.08, far, 7)
        m.pop()
        m.pop()
    both(a, draw, 0)
    return a


def shovel_left() -> Asset:
    """He stopped shovelling here: the shovel stands in the snow in mid path, his gloves beside it. (Until round four her coat hung over it; it hangs by the door now, where one can go in.)"""
    a = Asset("shovel_left")

    def draw(m: Fine, far: bool) -> None:
        wood = (0.74, 0.58, 0.38, 0.3)
        m.push((0, 0, 0), pitch=11, roll=-7)
        n = 4 if far else 13
        m.tube([(0, 0, 0.18), (0, 0, 1.22)], 0.0155, "wood_raw", n, wood, caps=False)
        for s in (-1, 1):
            m.tube([(0, 0, 1.2), (s * 0.05, 0, 1.25), (s * 0.055, 0, 1.33)], 0.0095, "metal", 3 if far else 9, plain("#8c8f92", "metal"), caps=False)
        bar(m, (-0.066, 0, 1.33), (0.066, 0, 1.33), 0.015, "wood_raw", wood, far, 12)
        # The blade: curved sheet, a ribbed face, half in the snow.
        blade = lambda u, v: np.stack([(u - 0.5) * (0.46 - 0.05 * v), -0.055 * np.cos((u - 0.5) * np.pi) * (0.4 + 0.6 * v) - 0.05 * (1 - v) ** 2 + 0.006 * (np.sin(u * 44) > 0.4), -0.14 + 0.44 * v], -1)
        nu, nv = (3, 1) if far else (22, 7)
        steel, back = plain("#74797d", "metal"), plain("#4c4f52", "metal")
        m.grid(blade, nu, nv, "metal", steel)
        m.grid(lambda u, v: blade(1 - u, v) + (0, 0.003, 0), nu, nv, "metal", back)
        if not far:
            # Its upper edge is rolled over, all along the curve.
            top = blade(np.linspace(0, 1, 13), np.ones(13))
            m.tube(top, 0.0075, "metal", 8, steel)
            m.add(np.vstack([top, [(0, 0.002, 0.298)]]), [(i, i + 1, 13) for i in range(12)], "metal", steel, smooth=True)
            m.add(np.vstack([top, [(0, 0.002, 0.294)]]), [(i + 1, i, 13) for i in range(12)], "metal", back, smooth=True)
            m.lathe([(0.017, 0.16), (0.02, 0.18), (0.02, 0.42), (0.0165, 0.44)], "metal", 14, tint=steel)
        # A cap of snow on its grip: it has stood here for an hour.
        heap(m, (0.0, 0.0, 1.342), (0.062, 0.02), 0.03, far, 3)
        m.pop()
        # His gloves, dropped.
        for x, y, turn in ((-0.42, -0.2, 40), (-0.52, -0.02, 110)):
            m.push((x, y, 0.012), yaw=turn)
            t = plain("#7a5630", "cloth_plain")
            if far:
                m.tube([(0, 0.09, 0.022), (0, 0.03, 0.02), (0, -0.04, 0.022)], [0.036, 0.03, 0.04], "cloth_plain", 4, t)
            else:  # Fallen flat, the cuff open and gone oval, the palm fuller toward the knuckles.
                q = np.linspace(0, 2 * np.pi, 17)
                rows = [np.stack([w * np.cos(q), np.full(17, y_), 0.004 + h * (1 + np.sin(q) * np.where(np.sin(q) < 0, 1.0, 0.95))], -1) for y_, w, h in ((0.112, 0.045, 0.019), (0.095, 0.044, 0.018), (0.065, 0.038, 0.017), (0.035, 0.034, 0.017), (0.005, 0.038, 0.019), (-0.025, 0.043, 0.019), (-0.048, 0.044, 0.016), (-0.062, 0.040, 0.010))]
                m.add(np.vstack(rows), [(j * 17 + i, j * 17 + i + 1, (j + 1) * 17 + i + 1, (j + 1) * 17 + i) for j in range(7) for i in range(16)], "cloth_plain", t, smooth=True)
                m.add(np.vstack([rows[0], rows[0] * (0.9, 1, 0.9) + (0, -0.03, 0.001)]), [(i, 17 + i, 18 + i, i + 1) for i in range(16)], "cloth_plain", tuple(c * 0.35 for c in t[:3]) + (0.0,), smooth=True)
            if not far:
                for k in range(4):
                    m.tube([(-0.03 + 0.02 * k, -0.04, 0.022), (-0.036 + 0.024 * k, -0.085, 0.022), (-0.036 + 0.024 * k, -0.12 - 0.01 * (k in (1, 2)), 0.012)], [0.0125, 0.0115, 0.0085], "cloth_plain", 9, t)
                m.tube([(0.03, 0.01, 0.02), (0.062, -0.02, 0.016), (0.07, -0.05, 0.012)], [0.0145, 0.0125, 0.009], "cloth_plain", 9, t)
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
