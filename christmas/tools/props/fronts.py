"""What belongs to the ways to the doors (tools/walks.py): the machine that cleared the widow's walk, the dustpan that stood in for a shovel, paper bags with a candle in each, rods that say where a drive ends."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from palette import PALETTE
from pieces import soft_box
from shape import Array, Asset, Fine, Vec, both, clay, np, plain
from things import heap, ridge

Tint = tuple[float, ...]


def both_sides(m: Fine, fn: Callable[[Array, Array], Array], nu: int, nv: int, mat: str, tint: Tint, back: Tint | None = None, thick: float = 0.003) -> None:
    """Sheet metal: its outside, and its inside a little behind it."""
    m.grid(fn, nu, nv, mat, tint)

    def inner(u: Array, v: Array) -> Array:
        e = 1e-3
        p = fn(1 - u, v)
        n = np.cross(fn(np.clip(1 - u + e, 0, 1), v) - fn(np.clip(1 - u - e, 0, 1), v), fn(1 - u, np.clip(v + e, 0, 1)) - fn(1 - u, np.clip(v - e, 0, 1)))
        return p - n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12) * thick
    m.grid(inner, nu, nv, mat, back or tint)


def edge(m: Fine, points: Sequence[Vec], r: float, mat: str, tint: Tint, n: int = 6) -> None:
    """The rolled rim of a sheet."""
    m.tube(points, r, mat, n, tint)


def snow_blower() -> Asset:
    """His: the weekend father's from next door. Twelve years old, orange gone dull, started with a rope. It has just done the old lady's walk: snow packed in the auger, the engine's cowl melted bare, a glove on one grip. Nose toward -y."""
    a = Asset("snow_blower")
    red, dark, steel, black = plain("#a8481f", "paint"), plain("#6a2c14", "paint"), plain("#8b8e90", "metal"), plain("#1d1d1f", "paint")

    def draw(m: Fine, far: bool) -> None:
        k = lambda near, away: away if far else near
        w = 0.325
        # The housing: a trough rolled out of one sheet, open to the front, a plate at each end.
        arc = clay.smooth([(-0.60, 0.028), (-0.40, 0.024), (-0.235, 0.075), (-0.165, 0.235), (-0.205, 0.40), (-0.33, 0.485), (-0.47, 0.50)], k(31, 7))

        def trough(u: Array, v: Array) -> Array:
            t = v * (len(arc) - 1)
            y, z = (np.interp(t, np.arange(len(arc)), arc[:, j]) for j in (0, 1))
            return np.stack([w - 2 * w * u, y, z], -1)
        both_sides(m, trough, k(4, 1), k(30, 6), "paint", red, dark)
        for s in (-1, 1):
            ring = np.array([(s * w, y, z) for y, z in arc])
            hub = np.array([(s * w, -0.42, 0.25)])
            v, n = np.vstack([ring, hub]), len(ring)
            f = [(i, i + 1, n) if s > 0 else (i + 1, i, n) for i in range(n - 1)] + [(n - 1, 0, n) if s > 0 else (0, n - 1, n)]
            m.add(v + (s * 0.002, 0, 0), f, "paint", red)
            m.add(v - (s * 0.002, 0, 0), [q[::-1] for q in f], "paint", dark)
            if not far:
                edge(m, [(s * w, y, z) for y, z in arc], 0.0055, "paint", red)
                m.box((s * w - 0.004, -0.62, 0.004), (s * w + 0.012, -0.30, 0.05), "metal", steel)  # the shoe it slides on
                for y, z in ((-0.55, 0.06), (-0.36, 0.06)):
                    m.push((s * (w + 0.006), y, z), roll=90 * s)
                    m.lathe([(0.012, 0), (0.012, 0.007), (0, 0.009)], "metal", 6, tint=steel)
                    m.pop()
        edge(m, [(-w, -0.60, 0.028), (w, -0.60, 0.028)], 0.004, "metal", steel)
        # The auger: two ribbons wound against each other toward the middle, their edges worn bright.
        c, n = np.array([0, -0.42, 0.25]), k(30, 9)
        m.tube([c + (-w, 0, 0), c + (w, 0, 0)], 0.014, "metal", k(10, 4), steel, caps=False)
        for s in (-1, 1):
            def ribbon(u: Array, v: Array, s: int = s) -> Array:
                t = v * 2 * np.pi * 1.6 * s + 0.4
                r = 0.105 + 0.085 * u
                r = r + 0.006 * np.sign(np.sin(v * 90)) * (u > 0.9)
                return c + np.stack([s * (0.055 + v * (w - 0.075)), r * np.cos(t), r * np.sin(t)], -1)
            for turn in (0, 1):
                m.grid((lambda u, v, g=ribbon: g(1 - u, v)) if turn else ribbon, k(3, 1), n, "paint", dark)
            for t in (0.2, 0.55, 0.9):
                p = ribbon(np.array([0.1]), np.array([t]))[0]
                m.tube([(p[0], c[1], c[2]), tuple(p)], 0.008, "paint", k(6, 3), dark, caps=False)
        m.push(tuple(c), roll=90)
        m.lathe([(0.02, -0.05), (0.034, -0.0435), (0.0435, -0.032), (0.0485, -0.017), (0.05, 0), (0.0485, 0.017), (0.0435, 0.032), (0.034, 0.0435), (0.02, 0.05)], "metal", k(16, 6), tint=steel)
        m.pop()
        # Behind it the fan's drum, and the neck of the chute.
        m.push((0, -0.20, 0.27), pitch=-90)
        m.lathe([(0.0, -0.13), (0.155, -0.13), (0.163, -0.12), (0.163, 0.02)], "paint", k(26, 8), tint=red)
        m.pop()
        m.lathe([(0.082, 0.40), (0.082, 0.47), (0.098, 0.474), (0.098, 0.488), (0.084, 0.492)], "paint", k(24, 8), (0, -0.125, 0), red)

        def chute(u: Array, v: Array) -> Array:
            """Three quarters of a pipe that leans over to its left the higher it goes, and flares."""
            t, q = (u - 0.5) * np.pi * 1.35, clay.smooth([(0, -0.125, 0.485), (-0.005, -0.125, 0.62), (-0.05, -0.13, 0.76), (-0.15, -0.135, 0.875)], 24)
            p = np.stack([np.interp(v * 23, np.arange(24), q[:, j]) for j in range(3)], -1)
            lean = np.interp(v, [0, 0.45, 1], [0, 0.18, 0.95])
            out, r = np.stack([np.cos(lean), 0 * lean, np.sin(lean)], -1), (0.079 + 0.012 * v)[:, None]
            return p + r * (np.cos(t)[:, None] * out + np.sin(t)[:, None] * np.array([0, 1.0, 0]))
        both_sides(m, chute, k(16, 5), k(12, 4), "paint", red, plain("#4a4442", "paint"))
        if not far:
            for u in (0.0, 1.0):
                edge(m, [tuple(p) for p in chute(np.full(13, u), np.linspace(0, 1, 13))], 0.0042, "paint", red)
            edge(m, [tuple(p) for p in chute(np.linspace(0, 1, 15), np.ones(15))], 0.0042, "paint", red)
        # The lip on top that says how far it throws, held by a wing nut.
        lip = lambda u, v: chute(u, np.ones_like(u)) + v[:, None] * np.array([-0.115, 0, 0.022]) + (v * (1 - (2 * u - 1) ** 2))[:, None] * np.array([0.0, 0, -0.03])
        both_sides(m, lambda u, v: lip(0.24 + 0.52 * u, v), k(8, 3), k(3, 1), "paint", black)
        # The gear case between the wheels, the engine on it.
        soft_box(m, (-0.15, -0.09, 0.15), (0.15, 0.30, 0.40), 0.02, "paint", red, far)
        soft_box(m, (-0.125, -0.02, 0.40), (0.125, 0.25, 0.56), 0.03, "paint", black, far)
        soft_box(m, (-0.10, -0.03, 0.57), (0.115, 0.11, 0.675), 0.035, "paint", plain("#c9c4b6", "paint"), far)  # the tank
        m.lathe([(0.026, 0.672), (0.03, 0.676), (0.03, 0.69), (0.024, 0.696), (0, 0.697)], "plastic", k(16, 6), (0.03, 0.035, 0), black)
        m.push((0, 0.245, 0.475), pitch=-90)
        m.lathe([(0.118, 0), (0.118, 0.028), (0.1155, 0.037), (0.109, 0.0455), (0.098, 0.053), (0.084, 0.0585), (0.066, 0.0625), (0.035, 0.0658), (0, 0.0665)], "paint", k(28, 9), tint=black)
        if not far:
            for t in np.arange(12) * np.pi / 6:  # slots the wheel breathes through
                m.push((0, 0, 0.0565), yaw=float(np.degrees(t)))
                m.box((0.052, -0.005, 0.0), (0.09, 0.005, 0.0065), "rubber", plain("#0d0d0e", "rubber"))
                m.pop()
        m.pop()
        # Muffler, black with rust round its seam, behind a cage of wire.
        m.push((0.165, 0.09, 0.50), roll=90)
        m.lathe([(0, -0.045), (0.05, -0.045), (0.06, -0.035), (0.06, -0.004), (0.065, 0), (0.06, 0.004), (0.06, 0.035), (0.05, 0.045), (0, 0.045)], "metal", k(20, 7), tint=plain("#5a4438", "metal"))
        m.pop()
        if not far:
            for z in (0.455, 0.50, 0.545):
                m.tube(clay.smooth([(0.13, 0.0, z), (0.215, 0.02, z), (0.225, 0.09, z), (0.215, 0.16, z), (0.13, 0.18, z)], 13), 0.0028, "metal", 5, steel, caps=False)
            m.tube(clay.smooth([(-0.07, -0.02, 0.50), (-0.11, -0.06, 0.53), (-0.14, -0.02, 0.50), (-0.13, 0.03, 0.46)], 14), 0.0038, "rubber", 6, plain("#141415", "rubber"), caps=False)
            # The rope's grip, where one pulls.
            m.push((0.10, 0.27, 0.565), yaw=8)
            m.tube([(-0.045, 0, 0), (-0.02, 0, -0.004), (0.02, 0, -0.004), (0.045, 0, 0)], [0.0085, 0.0095, 0.0095, 0.0085], "rubber", 10, plain("#141415", "rubber"))
            m.pop()
        # Wheels with chevrons deep enough to hold snow.
        for s in (-1, 1):
            m.push((s * 0.245, 0.13, 0.198), roll=90)
            prof = [(0.105, -0.045), (0.121, -0.053), (0.14, -0.0565), (0.158, -0.0565), (0.172, -0.053), (0.1815, -0.0445), (0.1865, -0.03), (0.189, 0), (0.1865, 0.03), (0.1815, 0.0445), (0.172, 0.053), (0.158, 0.0565), (0.14, 0.0565), (0.121, 0.053), (0.105, 0.045)]
            m.lathe(prof if not far else prof[::7], "rubber", k(32, 10), tint=plain("#242426", "rubber"))
            for q in (-1, 1):
                rim = [(0.107, 0.042), (0.10, 0.03), (0.06, 0.018), (0.035, 0.03), (0.0, 0.032)]
                m.push((0, 0, 0), roll=0 if q > 0 else 180)
                m.lathe(rim, "paint", k(24, 8), tint=plain("#c9c4b6", "paint"))
                m.pop()
            if not far:
                for i in range(18):
                    for q in (-1, 1):
                        m.push(yaw=20 * i + (10 if q > 0 else 0))
                        m.push((0.186, 0, q * 0.026), pitch=q * 32)
                        m.box((-0.006, -0.011, -0.032), (0.013, 0.011, 0.032), "rubber", plain("#242426", "rubber"))
                        m.pop()
                        m.pop()
            m.pop()
        # Handles, the plate between them, levers.
        for s in (-1, 1):
            m.tube(clay.smooth([(s * 0.16, 0.12, 0.30), (s * 0.2, 0.42, 0.56), (s * 0.235, 0.70, 0.86), (s * 0.245, 0.86, 0.90), (s * 0.245, 1.0, 0.90)], k(18, 6)), 0.0125, "paint", k(12, 4), black)
            m.tube([(s * 0.245, 0.885, 0.90), (s * 0.245, 0.995, 0.90), (s * 0.245, 1.012, 0.90)], [0.0175, 0.0175, 0.013], "rubber", k(14, 5), plain("#161617", "rubber"))
            m.tube(clay.smooth([(s * 0.245, 0.80, 0.93), (s * 0.243, 0.86, 0.972), (s * 0.243, 0.99, 0.965)], k(9, 3)), 0.006, "paint", k(8, 3), red)
        plate = lambda u, v: np.stack([(0.5 - u) * 0.45, 0.66 + 0.085 * v, 0.825 + 0.075 * v + 0.004 * np.sin(v * np.pi)], -1)
        both_sides(m, plate, k(2, 1), k(4, 1), "paint", black)
        if not far:
            m.box((-0.05, 0.675, 0.848), (-0.038, 0.73, 0.902), "rubber", plain("#0b0b0c", "rubber"))
            m.tube([(-0.044, 0.70, 0.83), (-0.044, 0.69, 0.99)], 0.0055, "metal", 8, steel)
            m.push((-0.044, 0.689, 0.99))
            m.lathe([(0.008, -0.004), (0.019, 0.006), (0.021, 0.02), (0.014, 0.032), (0, 0.035)], "plastic", 14, tint=plain("#1a1a1c"))
            m.pop()
            # The crank that turns the chute: a long rod past the engine, bent into a handle.
            m.tube(clay.smooth([(-0.13, -0.10, 0.50), (-0.17, 0.30, 0.70), (-0.19, 0.70, 0.90), (-0.195, 0.80, 0.945)], 14), 0.0058, "metal", 8, steel, caps=False)
            m.tube([(-0.195, 0.80, 0.945), (-0.12, 0.815, 0.95), (-0.12, 0.90, 0.985)], 0.0058, "metal", 8, steel)
            m.tube([(-0.12, 0.89, 0.982), (-0.12, 0.955, 1.008)], 0.011, "plastic", 10, plain("#1a1a1c"))
        # What it still holds: packed in the trough, and thrown up on the wheels.
        heap(m, (-0.17, -0.40, 0.03), (0.15, 0.17), 0.15, far, 4, 0.8, 0 if far else 20)
        heap(m, (0.18, -0.38, 0.03), (0.13, 0.16), 0.11, far, 5, 0.8, 0 if far else 20)
        if not far:
            for s in (-1, 1):
                heap(m, (s * 0.245, 0.13, 0.374), (0.05, 0.085), 0.03, False, 7 + s, 0.85, 16)
            heap(m, (0.0, 0.70, 0.905), (0.07, 0.02), 0.012, False, 12, 0.8, 12)
        ridge(m, [(x, -0.35, 0.502 + 0.0 * x) for x in np.linspace(-0.3, 0.3, 4 if far else 9)], 0.2, 0.045, far, 3)
        # His other glove hangs over the grip.
        g = plain("#6b4a28", "cloth_plain")
        m.tube(clay.smooth([(0.245, 0.93, 0.83), (0.245, 0.93, 0.90), (0.247, 0.932, 0.932), (0.252, 0.94, 0.90), (0.258, 0.945, 0.81)], k(12, 4)), [0.032, 0.034, 0.03, 0.036, 0.038, 0.04, 0.04, 0.04, 0.04, 0.038, 0.034, 0.026] if not far else 0.035, "cloth_plain", k(14, 5), g)

    both(a, draw, 0)
    a.solid_poly([(-0.33, -0.60), (0.33, -0.60), (0.28, 1.0), (-0.28, 1.0)], 0.95)
    return a


def dustpan_left() -> Asset:
    """First house, first snow: he had no shovel. A dustpan got him this far, standing now in the snow where he gave up, its hand brush beside it."""
    a = Asset("dustpan_left")
    red = plain("#a62320")

    def draw(m: Fine, far: bool) -> None:
        k = lambda near, away: away if far else near
        m.push((0, 0, -0.03), pitch=-16, roll=7, yaw=12)

        def pan(u: Array, v: Array) -> Array:
            """Stands on its front edge: x across, z from that edge up to the grip; its three walls bend toward the front."""
            x, wide = 2 * u - 1, 0.15 - 0.018 * v
            wall = 0.055 * np.clip(v / 0.5, 0.12, 1)
            q = np.clip(np.abs(x) - 0.78, 0, 1) / 0.22
            back = np.clip(v - 0.82, 0, 1) / 0.18
            return np.stack([np.sign(x) * (np.minimum(np.abs(x), 0.86) / 0.86) * wide * (1 + 0.04 * q), -wall * q**1.6 - 0.05 * back**1.6 * (1 - q) - 0.05 * back**1.6 * q * 0.2, 0.235 * np.minimum(v, 0.93) / 0.93], -1)
        both_sides(m, lambda u, v: pan(1 - u, v), k(26, 6), k(16, 4), "plastic", red, red, 0.0025)
        m.tube(clay.smooth([(0, -0.03, 0.232), (0, -0.026, 0.262), (0, -0.02, 0.30), (0, -0.014, 0.362)], k(12, 4)), np.interp(np.linspace(0, 1, k(12, 4)), [0, 0.3, 0.8, 1], [0.017, 0.012, 0.0155, 0.009]), "plastic", k(14, 5), red)
        if not far:
            heap(m, (0, -0.02, 0.366), (0.012, 0.011), 0.009, False, 1, 0.9, 10)
        heap(m, (0.0, -0.03, 0.02), (0.10, 0.045), 0.075, far, 3, 0.8, k(18, 6))
        m.pop()
        # The brush, bristles up, snow combed into them.
        m.push((0.27, 0.10, 0.012), yaw=68, roll=6)
        m.tube(clay.smooth([(0, -0.17, 0.016), (0, -0.05, 0.013), (0, 0.0, 0.016)], k(9, 3)), np.interp(np.linspace(0, 1, k(9, 3)), [0, 0.15, 0.7, 1], [0.008, 0.013, 0.010, 0.014]), "plastic", k(12, 4), red)
        soft_box(m, (-0.02, 0.0, 0.004), (0.02, 0.19, 0.022), 0.007, "plastic", red, far)
        tuft = lambda u, v: np.stack([(u - 0.5) * (0.032 + 0.018 * v), 0.095 + 0.0 * u, 0.02 + 0.045 * v], -1)
        rng = np.random.default_rng(2)
        for y in np.linspace(0.012, 0.178, k(11, 3)):
            for s in (0, 1):
                lean = rng.uniform(-0.006, 0.006)
                m.grid(lambda u, v, y=y, s=s, lean=lean: tuft(1 - u if s else u, v) + np.stack([0 * u, y - 0.095 + lean * v + (0.004 if s else -0.004), 0.003 * np.sin(u * 40)], -1), k(6, 2), 2, "cloth_plain", plain("#c9b48a", "cloth_plain"))
        heap(m, (0.0, 0.10, 0.052), (0.02, 0.07), 0.018, far, 8, 0.9, k(16, 6))
        m.pop()
    both(a, draw, 0)
    return a


def bag(name: str, lit: bool, seed: int) -> Asset:
    """A paper bag with sand in it and a stub of candle, its rim turned down twice. By its light one sees the stub's shadow and the folds. `lit` false: the wick has drowned in snow."""
    a = Asset(name)
    rng = np.random.default_rng(seed)
    lean, swell = rng.uniform(-0.012, 0.012, 2), rng.uniform(0.8, 1.2)

    def draw(m: Fine, far: bool) -> None:
        k = lambda near, away: away if far else near
        tall = 0.235

        def skin(u: Array, v: Array, off: float = 0.0) -> Array:
            """Round a box with soft corners, creased down the middle of its narrow sides."""
            t = u * 2 * np.pi
            c, s = np.cos(t), np.sin(t)
            c, s = np.sign(c) * np.abs(c) ** 0.42, np.sign(s) * np.abs(s) ** 0.42
            belly = 1 + 0.05 * swell * np.sin(np.pi * np.clip(v, 0, 1)) + 0.012 * np.sin(5 * t + 9 * v)
            tuck = 0.014 * np.exp(-((np.minimum(np.abs(np.sin(t)), 1) / 0.25) ** 2)) * np.clip(v * 1.6 - 0.2, 0, 1)
            x, y = (0.068 * belly + off - tuck) * c, (0.045 * belly + off) * s
            return np.stack([x + lean[0] * v, y + lean[1] * v, tall * v + 0.003 * np.sin(3 * t + seed) * v], -1)
        paper = np.array([0.86, 0.43, 0.12])

        def glow(p: Array) -> Array:
            """Brightest at the flame's height, and where the paper is nearest to it."""
            z = p[:, 2]
            much = 0.95 * np.exp(-(((z - 0.10) / 0.075) ** 2)) + 0.30 * np.exp(-(((z - 0.16) / 0.12) ** 2)) + 0.05
            much *= 0.72 + 0.28 * np.exp(-((np.hypot(p[:, 0] - lean[0] * z / tall, p[:, 1]) - 0.045) / 0.02).clip(0) ** 2)
            much *= np.where(z < 0.045, 0.35, 1)  # the sand
            return much

        def sheet(fn: Callable[[Array, Array], Array], nu: int, nv: int, dim: float = 1.0) -> None:
            u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            p = fn(u.ravel(), v.ravel())
            g = glow(p) * dim
            q = np.c_[np.broadcast_to(paper, (len(p), 3)) * (0.75 + 0.25 * np.clip(g, 0, 1))[:, None], np.clip(g * 0.40 / 8, 0, 1)] if lit else np.broadcast_to(plain("#cbb692", "paper"), (len(p), 4))
            n = nu + 1
            m.add(p, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)], "lit" if lit else "paper", np.array(q), p[:, [0, 2]], smooth=True)
        nu = k(32, 8)
        sheet(lambda u, v: skin(u, v), nu, k(12, 3))
        sheet(lambda u, v: skin(1 - u, 0.2 + 0.8 * v, -0.0015), nu, k(8, 2), 1.15)
        # Turned down, twice as thick, so half as bright.
        sheet(lambda u, v: skin(u, 0.86 + 0.145 * v, 0.0035), nu, k(3, 1), 0.55)
        if not far:
            sheet(lambda u, v: skin(u, np.full_like(u, 1.005), 0.0035 - 0.005 * v), nu, 1, 0.7)
        sand = plain("#a08a62", "cloth_plain")
        m.add(np.array([*skin(np.arange(12) / 12, np.full(12, 0.17), -0.002), (0, 0, 0.044)]), [(i, (i + 1) % 12, 12) for i in range(12)], "cloth_plain", sand, smooth=True)
        wax = plain("#d8cfb8")
        m.lathe([(0.019, 0.03), (0.019, 0.072), (0.0165, 0.076), (0.007, 0.0725), (0, 0.072)], "plastic", k(16, 6), tint=wax)
        if not far:
            m.tube([(0, 0, 0.071), (0.0006, 0, 0.078), (0.002, 0, 0.083)], 0.0009, "rubber", 5, plain("#101010", "rubber"))
        if not lit:
            heap(m, (lean[0], lean[1], 0.05), (0.055, 0.034), 0.05, far, seed + 3, 0.6, k(16, 6))
    both(a, draw, 0)
    if lit:
        a.lamp("candle", (0, 0, 0.098), 0.05, (1, 0.42, 0.10), 0.02)
    return a


def paper_light() -> Asset:
    return bag("paper_light", True, 3)


def paper_light_b() -> Asset:
    return bag("paper_light_b", True, 8)


def paper_light_out() -> Asset:
    return bag("paper_light_out", False, 5)


def drive_rod() -> Asset:
    """A rod of fibreglass at the edge of a drive, so that whoever ploughs knows where it is: one reflector to each side, which only a lamp finds."""
    a = Asset("drive_rod")

    def draw(m: Fine, far: bool) -> None:
        n = 4 if far else 10
        m.push((0, 0, 0), pitch=2.5, roll=-1.5)
        m.tube([(0, 0, -0.1), (0, 0, 1.15)], 0.004, "plastic", n, plain("#c8501c"))
        for s in (-1, 1):
            m.push((0, -s * 0.0045, 1.06), pitch=90 * s)
            m.lathe([(0.036, -0.003), (0.0375, 0.001), (0.0355, 0.004)], "metal", 8 if far else 24, tint=plain("#9a9c9e", "metal"))
            m.lathe([(0.0355, 0.004), (0.03, 0.0052), (0, 0.006)], "cat_eye" if CAT_EYE else "plastic", 8 if far else 24, tint=plain("#e07a14"))
            m.pop()
        m.lathe([(0.0055, 1.145), (0.0065, 1.15), (0.005, 1.16), (0, 1.163)], "plastic", n, tint=plain("#1a1a1c"))
        heap(m, (0, 0, 1.158), (0.007, 0.007), 0.008, far, 2, 1, 6 if far else 10)
        m.pop()
    both(a, draw, 0)
    return a


def tree_lead() -> Asset:
    """What feeds a lit sapling: the last string's plug in a white outdoor lead, taped to the trunk, down it and off under the snow toward the house."""
    a = Asset("tree_lead")

    def draw(m: Fine, far: bool) -> None:
        white = plain("#cfcabb")
        m.tube(clay.smooth([(0.0, 0.050, 0.42), (0.004, 0.054, 0.30), (0.02, 0.078, 0.12), (0.05, 0.13, 0.02), (0.11, 0.28, 0.006), (0.09, 0.52, 0.010), (0.21, 0.78, 0.004), (0.20, 1.0, -0.03)], 9 if far else 36), 0.0042, "plastic", 3 if far else 7, white, caps=False)
        if far:
            return
        soft_box(m, (-0.015, 0.040, 0.415), (0.015, 0.062, 0.462), 0.005, "plastic", white)
        soft_box(m, (-0.012, 0.042, 0.464), (0.012, 0.060, 0.496), 0.005, "rubber", plain("#1a3a20", "rubber"))
        m.tube(clay.smooth([(0.0, 0.051, 0.496), (-0.002, 0.050, 0.53), (-0.02, 0.036, 0.60)], 9), 0.0022, "rubber", 6, plain("#1a3a20", "rubber"), caps=False)
    both(a, draw, 0)
    return a


CAT_EYE = "cat_eye" in PALETTE
"""Glass beads that throw a lamp's light back where it came from: once the page knows them."""
ASSETS: list[Callable[[], Asset]] = [snow_blower, dustpan_left, paper_light, paper_light_b, paper_light_out, drive_rod, tree_lead]
