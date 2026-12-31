"""What stands in the park: the warming hut, benches, swings, sleds, the toy train under the tree, the telephone, and a few things of stone and iron."""

from __future__ import annotations

from car_parts import curved
from car_seen import unseen
from lying import combed, settle
from pressed import cap, case, plate, rounded, screw, sticker
from shape import (
    Asset,
    Coat,
    Fine,
    Sculpt,
    Vec,
    both,
    clay,
    every,
    grown,
    lay,
    np,
    plain,
    rgb,
    rough,
    settled,
    snowed,
)
from things import drift, heap, icicle, line, log, ridge, turned, wire

GREY = (0.70, 0.83, 0.95, 0.3)
"""Boards nobody has painted for forty years: silver, and light enough to be made out where no lamp reaches."""


def sawn(m: Fine, a: Vec, b: Vec, r: float, seed: int, n: int = 18) -> None:
    """A length of a trunk, sawn off, its end at b to be seen: not quite round, bark round it, the rings inside, a crack from the heart."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 0, 1.0))
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    t = np.arange(n) / n * 2 * np.pi
    q = r * (1 + rng.uniform(0.02, 0.06) * np.cos(2 * t + rng.uniform(0, 6)) + rng.uniform(0.005, 0.02) * np.sin(3 * t + rng.uniform(0, 6)))[:, None]
    ring = lambda c, k: c + k * q * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
    skin = np.vstack([ring(a, rng.uniform(0.94, 1.0)), ring(b, 1.0)])
    side = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    m.add(skin, side, "bark_maple", (0.5, 0.46, 0.42, 0), smooth=True)
    m.add(skin[:n], [range(n)[::-1]], "wood_raw", (0.5, 0.42, 0.32, 0))
    pale = rng.uniform(0.62, 0.95) * np.array((1.0, 0.86, 0.66, 0))
    heart = b + (u * rng.normal(0, 0.1) + w * rng.normal(0, 0.1)) * r + d * 0.002
    m.add(np.vstack([ring(b, 1.0), ring(b, 0.90) + d * 0.001]), side, "wood_raw", np.vstack([np.tile(pale * 0.45, (n, 1)), np.tile(pale * 0.9, (n, 1))]))
    m.add(np.vstack([ring(b, 0.90) + d * 0.001, heart]), [(i, (i + 1) % n, n) for i in range(n)], "wood_raw", np.vstack([np.tile(pale, (n, 1)), pale * 0.75]))
    k = rng.integers(n)
    e, side_ = ring(b, 0.8)[k] + d * 0.003, np.cross(d, ring(b, 1.0)[k] - b)
    side_ = side_ / np.linalg.norm(side_) * 0.0018
    m.add(np.array([heart + d * 0.001 - side_, e, heart + d * 0.001 + side_]), [(0, 1, 2)], "wood_raw", tuple(pale * 0.25))


def foot(m: Fine, round_: list[tuple[float, float]], far: bool) -> None:
    """The one low drift along a building's foot, from one side of its door round to the other: higher in the lee, nowhere quite gone, and out under the ground's own snow. round_: corners, counterclockwise from above."""
    q = np.asarray(round_, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.unique(np.r_[run, np.linspace(0, run[-1], 20 if far else 58)])
    s = s[np.r_[True, np.diff(s) > 0.05]]
    p = np.stack([np.interp(s, run, q[:, k]) for k in (0, 1)], -1)
    d = np.gradient(p, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], -1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    for _ in range(2):
        n[1:-1] = 0.25 * n[:-2] + 0.5 * n[1:-1] + 0.25 * n[2:]
    end = np.clip(np.minimum(s, s[-1] - s) / 0.55, 0, 1)
    end = end * end * (3 - 2 * end)
    high = (0.145 + 0.050 * np.sin(s * 0.83 + 0.6) + 0.030 * np.sin(s * 2.1 + 2.0) + 0.014 * np.sin(s * 5.3)) * (0.15 + 0.85 * end)
    wide = 0.50 + 0.10 * np.sin(s * 1.3 + 1.0) + 0.05 * np.sin(s * 3.7)
    rows = []
    for u in (0.0, 1.0) if far else (0.0, 0.22, 0.50, 1.0):
        rows.append(np.c_[p + n * (wide * u - 0.03)[:, None], high * (1 - u) ** 1.6 * (1 + 0.10 * np.sin(s * 4.1 + 5 * u) * (u > 0)) - 0.20 * u**2.0])
    v, k = np.vstack(rows), len(s)
    m.add(v, [(j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1) for j in range(len(rows) - 1) for i in range(k - 1)], "snow", (0.45, 0.45, 0.5, 0.0), uv=v[:, :2], smooth=True)


def hut() -> Asset:
    """Where one laces one's skates: 4 by 3 m of boards gone grey, a stove going, a lantern in its one window. Nobody in it, mittens drying."""
    a = Asset("hut")
    W, D, H = 2.0, 3.0, 2.12
    peak, over = 3.15, 0.38
    win = (0.35, 1.45, 0.92, 1.82)  # x0, x1, z0, z1 in the front
    door = (-1.42, -0.58, 0.0, 1.93)
    slope = (peak - H) / (D / 2)

    def wall_front(m: Fine, y: float, side: int, mat: str, tint: tuple[float, ...]) -> None:
        """The front with its two holes; side -1 looks out, 1 looks in."""
        x = [-W, door[0], door[1], win[0], win[1], W]
        for x0, x1, z0, z1 in ((x[0], x[1], 0, H), (x[1], x[2], door[3], H), (x[2], x[3], 0, H), (x[3], x[4], 0, win[2]), (x[3], x[4], win[3], H), (x[4], x[5], 0, H)):
            q = [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]
            m.poly(q if side < 0 else q[::-1], mat, tint)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(6)
        t = GREY
        wall_front(m, 0, -1, "wood_raw", t)
        for s in (-1, 1):
            q = [(s * W, 0, 0), (s * W, D, 0), (s * W, D, H), (s * W, D / 2, peak), (s * W, 0, H)]
            m.poly(q if s > 0 else q[::-1], "wood_raw", t)
        m.poly([(W, D, 0), (-W, D, 0), (-W, D, H), (W, D, H)], "wood_raw", t)
        # Battens
        if not far:
            for x in np.arange(-W + 0.02, W + 0.01, 0.248):
                for z0, z1 in ([(0, H)] if not (door[0] - 0.05 < x < door[1] + 0.05 or win[0] - 0.05 < x < win[1] + 0.05) else [(door[3] + 0.08, H)] if x < 0 else [(0, win[2] - 0.08), (win[3] + 0.08, H)]):
                    k = rng.uniform(0.85, 1.12)
                    m.box((x - 0.022, -0.02, z0), (x + 0.022, 0, z1), "wood_raw", (*np.minimum(1, np.array((0.84, 0.97, 1.08)) * k), 0), skip="kbt")
            for s in (-1, 1):
                for y in np.arange(0.02, D + 0.01, 0.248):
                    x0, x1 = sorted((s * W, s * (W + 0.02)))
                    k = rng.uniform(0.85, 1.12)
                    m.box((x0, y - 0.022, 0), (x1, y + 0.022, H + (D / 2 - abs(y - D / 2)) * slope), "wood_raw", (*np.minimum(1, np.array((0.84, 0.97, 1.08)) * k), 0), skip="bt" + ("l" if s > 0 else "r"))
        for x in (-W, W):
            m.box((x - 0.05, -0.035, 0), (x + 0.05, 0.05, H), "wood_raw", (0.84, 0.96, 1.0, 0), skip="bt")
        # Roof boards, rafters' ends, the barge boards.
        for s in (-1, 1):
            y0, y1 = (-over, D / 2) if s < 0 else (D + over, D / 2)
            z0 = H - over * slope
            q = [(-W - 0.3, y0, z0), (W + 0.3, y0, z0), (W + 0.3, y1, peak), (-W - 0.3, y1, peak)]
            up = [(x, y, z + 0.05) for x, y, z in q]
            m.poly(up if s < 0 else up[::-1], "shingle")
            m.poly(q[::-1] if s < 0 else q, "planks", (0.62, 0.58, 0.53, 0))
            e = [q[0], q[1], up[1], up[0]]
            m.poly(e if s < 0 else e[::-1], "wood_raw", (0.80, 0.92, 1.0, 0))
            for x, i in ((-W - 0.3, 0), (W + 0.3, 1)):
                b = [q[i], q[3 - i], up[3 - i], up[i]]
                low = [(p[0], p[1], p[2] - 0.09 * (j < 2)) for j, p in enumerate(b)]
                m.poly(low if (s < 0) == (i == 1) else low[::-1], "wood_raw", (0.80, 0.92, 1.0, 0))
                low = [(p[0] - np.sign(x) * 0.024, p[1], p[2]) for p in low]
                m.poly(low[::-1] if (s < 0) == (i == 1) else low, "wood_raw", (0.80, 0.92, 1.0, 0))
            if not far:
                for x in np.arange(-W + 0.1, W, 0.62):
                    m.push((x, y0, z0), pitch=np.degrees(np.arctan(slope)) * (1 if s < 0 else -1))
                    m.box((-0.025, 0.02 if s < 0 else -over - 0.05, -0.1), (0.025, over + 0.05 if s < 0 else -0.02, -0.002), "wood_raw", (0.80, 0.92, 1.0, 0))
                    m.pop()
        # One blanket of snow over the ridge, thicker where the stove does not reach.
        ph = rng.uniform(0, 6.28, 6)
        half = np.hypot(D / 2 + over, (D / 2 + over) * slope)

        def snow(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            ease = lambda q: 0.5 - 0.5 * np.cos(np.pi * (0.5 - 0.5 * np.cos(np.pi * q)))
            u, v = 0.35 * ease(u) + 0.65 * u, 0.35 * ease(v) + 0.65 * v
            x, r = (u - 0.5) * 2 * (W + 0.33), (v - 0.5) * 2 * (half + 0.035)
            e = np.minimum(W + 0.33 - np.abs(x), half + 0.035 - np.abs(r))
            k = np.sqrt(np.clip(1 - (1 - np.clip(e / 0.15, 0, 1)) ** 2, 0, 1))
            deep = 0.17 + 0.016 * np.sin(x * 2.1 + ph[0] + np.sin(r * 1.7 + ph[1])) + 0.012 * np.sin(r * 4 + ph[2] + x)
            # Melted back round the stove pipe.
            deep = deep * np.clip(np.hypot(x + 0.95, r - 0.55) / 0.26 - 0.35, 0.02, 1)
            c, sn = 1 / np.hypot(1, slope), slope / np.hypot(1, slope)
            rr = np.sqrt(r * r + 0.12**2) - 0.03
            y = D / 2 + r * c
            z = peak + 0.05 - rr * sn + deep * k - 0.035 * (e < 1e-5) + 0.028
            bulge = 0.045 * np.sin(np.pi * np.clip(e / 0.15, 0, 1) ** 0.7)
            return np.stack([x + np.sign(x) * bulge * (W + 0.33 - np.abs(x) < 0.15), y + np.sign(r) * bulge * (half - np.abs(r) < 0.12), z], -1)
        m.grid(snow, 14 if far else 40, 10 if far else 34, "snow")
        # Stove pipe
        px, py = -0.95, D / 2 + 0.55 / np.hypot(1, slope)
        pz = peak - 0.55 * slope / np.hypot(1, slope)
        n = 7 if far else 22
        m.tube([(px, py, 1.0), (px, py, pz + 0.75)], 0.075, "metal", n, (0.16, 0.15, 0.15, 0.5), caps=False)
        m.lathe([(0.17, 0.0), (0.12, 0.05), (0.078, 0.09)], "metal", n, (px, py, pz + 0.0), (0.2, 0.19, 0.19, 0.5))
        m.lathe([(0.0, 0.0), (0.14, 0.0), (0.145, 0.015), (0.0, 0.085)], "metal", n, (px, py, pz + 0.80), (0.2, 0.18, 0.17, 0.5))
        heap(m, (px, py, pz + 0.83), 0.13, 0.09, far, 3)
        # Door: boards with a Z, not quite shut in summer, latched now.
        m.poly([(door[0], 0.02, 0), (door[1], 0.02, 0), (door[1], 0.02, door[3]), (door[0], 0.02, door[3])], "wood_raw", (0.34, 0.66, 0.62, 0.2))
        frame = (0.74, 0.72, 0.66, 0.3)
        for x0, x1, z0, z1 in ((door[0] - 0.08, door[0], 0, door[3] + 0.08), (door[1], door[1] + 0.08, 0, door[3] + 0.08), (door[0], door[1], door[3], door[3] + 0.08)):
            m.box((x0, -0.035, z0), (x1, 0.02, z1), "trim", frame, skip="k")
        if not far:
            for z in (0.32, 1.62):
                m.box((door[0] + 0.02, -0.008, z), (door[1] - 0.02, 0.02, z + 0.12), "wood_raw", (0.42, 0.80, 0.76, 0))
            m.poly([(door[0] + 0.04, -0.006, 0.44), (door[0] + 0.17, -0.006, 0.44), (door[1] - 0.04, -0.006, 1.62), (door[1] - 0.17, -0.006, 1.62)], "wood_raw", (0.42, 0.80, 0.76, 0))
            m.box((door[1] - 0.14, -0.03, 0.98), (door[1] - 0.05, 0.0, 1.01), "metal", (0.6, 0.6, 0.6, 0))
            m.tube([(door[1] - 0.12, -0.012, 0.86), (door[1] - 0.12, -0.05, 0.9), (door[1] - 0.12, -0.05, 1.08), (door[1] - 0.12, -0.012, 1.12)], 0.008, "metal", 5, (0.6, 0.6, 0.6, 0))
            # A thermometer nobody reads.
            m.bevel_box((-0.33, -0.028, 1.42), (-0.27, -0.004, 1.66), 0.006, "trim", (0.55, 0.5, 0.4, 0.2))
            m.box((-0.303, -0.031, 1.45), (-0.297, -0.028, 1.53), "plastic", plain("#a01818"))
        # Window: frame, six panes, a wedge of snow on each bar's foot.
        x0, x1, z0, z1 = win
        for b in ((x0 - 0.08, x0, z0 - 0.06, z1 + 0.08), (x1, x1 + 0.08, z0 - 0.06, z1 + 0.08), (x0, x1, z1, z1 + 0.08)):
            m.box((b[0], -0.04, b[2]), (b[1], 0.1, b[3]), "trim", frame)
        m.box((x0 - 0.11, -0.1, z0 - 0.06), (x1 + 0.11, 0.1, z0), "trim", frame)
        for x in np.linspace(x0, x1, 4)[1:-1]:
            m.box((x - 0.013, 0.015, z0), (x + 0.013, 0.045, z1), "trim", frame, skip="bt")
        zm = (z0 + z1) / 2
        m.box((x0, 0.015, zm - 0.015), (x1, 0.045, zm + 0.015), "trim", frame, skip="lr")
        ridge(m, line((x0 - 0.09, -0.045, z0 - 0.004), (x1 + 0.09, -0.045, z0 - 0.004), 4 if far else 14), 0.1, 0.055, far, 4)
        if not far:
            # Frost grown up from the corners of the glass.
            for i in range(3):
                for z in (z0, zm + 0.015):
                    a0, a1 = np.linspace(x0, x1, 4)[i : i + 2]
                    for c, s in ((a0 + 0.013, 1), (a1 - 0.013, -1)):
                        r1, r2 = rng.uniform(0.02, 0.085), rng.uniform(0.03, 0.10)
                        q = [(c, 0.02, z), (c + s * r1, 0.02, z), (c + s * r1 * 0.45, 0.02, z + r2 * 0.4), (c, 0.02, z + r2)]
                        m.poly(q if s > 0 else q[::-1], "snow")
        # Indoors, as much as a passer-by sees.
        warm = (0.95, 0.74, 0.5, 0)
        wall_front(m, 0.1, 1, "planks", warm)
        m.poly([(-W + 0.05, D - 0.05, 0), (W - 0.05, D - 0.05, 0), (W - 0.05, D - 0.05, H), (-W + 0.05, D - 0.05, H)], "planks", warm)
        for s in (-1, 1):
            q = [(s * (W - 0.05), 0.1, 0), (s * (W - 0.05), D - 0.05, 0), (s * (W - 0.05), D - 0.05, H), (s * (W - 0.05), 0.1, H)]
            m.poly(q[::-1] if s > 0 else q, "planks", warm)
        m.poly([(-W, 0.1, 0.06), (W, 0.1, 0.06), (W, D, 0.06), (-W, D, 0.06)], "planks", (0.4, 0.3, 0.2, 0))
        m.poly([(-W, 0.1, H), (-W, D, H), (W, D, H), (W, 0.1, H)], "planks", (0.45, 0.33, 0.22, 0))
        # Sill table with the lantern on it.
        m.box((0.2, 0.12, 0.78), (1.6, 0.55, 0.82), "wood_raw", (0.55, 0.42, 0.3, 0))
        k = 6 if far else 12
        lx, ly = 1.05, 0.33
        m.lathe([(0.075, 0.0), (0.078, 0.03), (0.05, 0.055), (0.035, 0.065)], "metal", k, (lx, ly, 0.82), plain("#8a2018", "metal"))
        m.lathe([(0.012, 0.07), (0.021, 0.10), (0.012, 0.14), (0.001, 0.17)], "lit", 6, (lx, ly, 0.82), (1.0, 0.5, 0.12, 0.95))
        m.lathe([(0.045, 0.235), (0.05, 0.245), (0.03, 0.28), (0.0, 0.29)], "metal", k, (lx, ly, 0.82), plain("#8a2018", "metal"))
        if not far:
            for s in (-1, 1):
                m.tube([(lx + s * 0.06, ly, 0.86), (lx + s * 0.062, ly, 1.06), (lx + s * 0.04, ly, 1.09)], 0.004, "metal", 5, plain("#8a2018", "metal"))
            m.tube([(lx - 0.045, ly, 1.08), (lx - 0.03, ly, 1.15), (lx + 0.03, ly, 1.15), (lx + 0.045, ly, 1.08)], 0.0025, "metal", 4)
            # Two mugs, a biscuit tin.
            for x, y, col in ((0.62, 0.3, "#d8d2c0"), (0.73, 0.4, "#28507a")):
                m.lathe([(0.036, 0.0), (0.04, 0.01), (0.04, 0.09), (0.035, 0.09), (0.034, 0.02), (0, 0.02)], "plastic", 16, (x, y, 0.82), plain(col))
                m.tube([(x - 0.039, y, 0.89), (x - 0.066, y, 0.875), (x - 0.062, y, 0.845), (x - 0.039, y, 0.838)], 0.005, "plastic", 5, plain(col))
            # A line of mittens, and a scarf over it.
            rope = line((0.0, 1.0, 1.98), (1.9, 1.15, 1.95), 9)
            rope[:, 2] -= 0.09 * np.sin(np.linspace(0, np.pi, 9))
            m.tube(rope, 0.0035, "cloth_plain", 4)
            for i, col in ((2, "#a02525"), (3, "#a02525"), (5, "#2c5a86"), (6, "#c9a23a")):
                x, y, z = rope[i]
                m.push((x, y, z - 0.19), yaw=rng.uniform(-25, 25))
                m.lathe([(0.0, 0.0), (0.03, 0.01), (0.045, 0.05), (0.043, 0.1), (0.034, 0.13), (0.038, 0.19), (0.0, 0.19)], "wool", 14, tint=plain(col, "wool"))
                m.tube([(0.035, 0, 0.11), (0.062, 0, 0.085), (0.064, 0, 0.055)], [0.018, 0.016, 0.008], "wool", 9, plain(col, "wool"))
                m.pop()
            # Benches along the walls and hooks.
            m.box((-0.3, D - 0.42, 0.42), (W - 0.05, D - 0.06, 0.47), "wood_raw", (0.5, 0.38, 0.27, 0))
            for x in (0.0, 0.75, 1.5):
                m.box((x, D - 0.4, 0.06), (x + 0.05, D - 0.1, 0.42), "wood_raw", (0.5, 0.38, 0.27, 0), skip="bt")
        # The stove
        n = 8 if far else 30
        iron = plain("#17161a", "metal")
        belly = [(0.2, 0.12), (0.24, 0.2), (0.27, 0.42), (0.23, 0.66), (0.17, 0.78), (0.2, 0.8), (0.19, 0.83), (0.075, 0.88), (0.075, 1.1)] if far else \
            [(0.2, 0.12), (0.225, 0.155), (0.246, 0.215), (0.262, 0.30), (0.270, 0.40), (0.264, 0.51), (0.244, 0.62), (0.212, 0.71), (0.178, 0.765), (0.176, 0.782), (0.203, 0.792), (0.200, 0.815), (0.182, 0.840), (0.13, 0.862), (0.079, 0.875), (0.075, 0.90), (0.075, 1.1)]
        m.lathe(belly, "metal", n, (px, py, 0.06), iron)
        m.push((px, py, 0.06), yaw=20)
        for z in (0.3, 0.36, 0.42):
            m.box((-0.07, -0.275, z), (0.07, -0.262, z + 0.022), "lit", (1.0, 0.16, 0.015, 0.4), skip="k")
        m.pop()
        # Icicles where the stove warms the eaves.
        eave = H - over * slope - 0.015
        count = 9 if far else 30
        for i in range(count):
            x = -W - 0.2 + (i + rng.uniform(-0.35, 0.35)) / count * (2 * W + 0.4)
            if np.sin(x * 2.4 + 1) + rng.uniform(-0.5, 0.6) < -0.35:
                continue
            icicle(m, (x, -over - 0.012, eave), rng.gamma(2.2, 0.055) + 0.04, rng.uniform(0.007, 0.014) * (1.6 if far else 1), 3 if far else 5)
        # Firewood against the right wall, under the eave.
        for row in range(5):
            for i in range(6 - (row == 4) * 2 - (row == 3)):
                y = 0.35 + i * 0.205 + 0.1 * (row % 2) + rng.normal(0, 0.012)
                r = rng.uniform(0.078, 0.102)
                x0 = W + 0.06 + rng.uniform(-0.02, 0.04)
                a_, b_ = (x0, y, 0.09 + row * 0.168), (x0 + 0.42, y + rng.normal(0, 0.015), 0.09 + row * 0.168)
                if far:
                    log(m, a_, b_, r, far, row * 10 + i)
                else:
                    sawn(m, a_, b_, r, row * 10 + i)
        ridge(m, [(W + 0.3, y, z) for y, z in ((0.33, 0.83), (0.5, 0.92), (0.75, 0.93), (1.0, 0.93), (1.22, 0.84), (1.45, 0.74))], 0.44, 0.12, far, 9)
        # Drift along the foot, a trodden step.
        foot(m, [(door[1] + 0.10, 0.0), (W, 0.0), (W, 0.22), (W + 0.46, 0.24), (W + 0.46, 1.44), (W, 1.60), (W, D), (-W, D), (-W, 0.0), (door[0] - 0.10, 0.0)], far)
        m.bevel_box((door[0] - 0.05, -0.42, -0.05), (door[1] + 0.05, -0.03, 0.06), 0.012, "planks", (0.4, 0.33, 0.27, 0.4))
        m.snow([(door[0] - 0.03, -0.4, 0.06), (door[1] + 0.03, -0.4, 0.06), (door[1] + 0.03, -0.05, 0.06), (door[0] - 0.03, -0.05, 0.06)], 0.045, 0.01, 0.2, 0.012, 3)
    both(a, draw)
    a.lamp("table", (1.05, 0.33, 0.97), 1.0, (1, 0.40, 0.09), 0.025, "hut")
    a.lamp("fire", (-0.86, 1.62, 0.42), 0.12, (1, 0.16, 0.015), 0.08, "hut")
    a.solid_box(-W - 0.05, -0.03, W + 0.05, D + 0.03)
    a.solid_box(W, 0.2, W + 0.52, 1.55, 0.95)
    a.sound("creak", (0, 1.5, 2.2))
    a.rooms.append({"name": "hut", "window": [[0.9, 0, 1.37], 1.1, 0.9, 0.92]})
    return a


def log_bench(name: str, seed: int, long: float = 0.86) -> tuple[Asset, Sculpt, object, object, list[Coat]]:
    """Half a trunk on two stumps."""
    a = Asset(name)
    c = Sculpt((-long - 0.1, -0.08, -0.26), (long + 0.1, 0.56, 0.26), 0.0105)
    rng = np.random.default_rng(seed)
    legs = []
    for s in (-1, 1):
        x = s * (long - 0.26) + rng.uniform(-0.04, 0.04)
        legs.append(c.limb([(x, -0.06, 0.015, 0.135), (x + rng.uniform(-0.02, 0.02), 0.27, 0, 0.12)], 0.01))
    c.push((0, 0.43, 0))
    trunk = c.shape_at(lambda x, y, z: np.maximum(np.maximum(np.sqrt((y * 1.05) ** 2 + z * z) - 0.195 + 0.012 * np.sin(x * 3.1 + 1), y), np.abs(x) - long), (0, 0, 0), (long, 0.2, 0.21), k=0.006)
    c.pop()
    del trunk
    rough(c, 0.008, 0.05, seed)
    f = c.field()
    ends = Coat(lambda p: long - 0.022 - np.abs(p[:, 0]), "wood_raw", (0.78, 0.66, 0.5), 0.05)
    top = Coat(every(lambda p: 0.412 - p[:, 1], lambda p: np.abs(p[:, 2]) - 0.19), "wood_raw", (0.55, 0.46, 0.36), 0.06)
    return a, c, f, legs, [top, ends]


def bench_log() -> Asset:
    a, _, f, _, paint = log_bench("bench_log", 5)
    white = settled(f, 0.125, round_=0.062, lip=0.020, steep=0.95, bumps=0.10, size=0.4, seed=5, ragged=0.030, keep=lambda x, z, y: (y > 0.38) * (0.92 + 0.16 * np.sin(2.4 * x + 1)))

    def draw(m: Fine, far: bool) -> None:
        lay(m, f, 260 if far else 2100, "bark_maple", (0.5, 0.45, 0.4), paint, far=far)
        snowed(m, f, 150 if far else 1100, white, far)
        for s in (-1, 1):
            drift(m, 0.135, 0.26, 0.10, far, s + 4, at=(s * 0.6, 0, 0))
    both(a, draw)
    a.solid_box(-0.88, -0.2, 0.88, 0.2, 0.45)
    return a


def skate(m: Fine, far: bool, laces: list[list[tuple[float, float, float]]]) -> None:
    """A child's white figure skate, standing on its blade, toe toward -y. Page axes while sculpting: toe toward z."""
    c = Sculpt((-0.06, 0.0, -0.12), (0.06, 0.235, 0.13), 0.0042)
    c.blob((0, 0.062, 0.055), (0.034, 0.027, 0.056), k=0.012)
    c.limb([(0, 0.063, -0.05, 0.029), (0, 0.075, 0.0, 0.0305), (0, 0.068, 0.045, 0.03)], 0.012)
    c.limb([(0, 0.075, -0.05, 0.029), (0, 0.12, -0.045, 0.030), (0, 0.18, -0.05, 0.0345)], 0.02)
    c.block((0, 0.222, -0.05), (0.06, 0.02, 0.06), clay.rotation(pitch=-8), round_=0.004, k=0.004, mode="carve")
    c.blob((0, 0.215, -0.048), (0.024, 0.035, 0.024), k=0.004, mode="carve")
    tongue = c.limb([(0, 0.1, 0.0, 0.017), (0, 0.155, -0.012, 0.0165), (0, 0.205, -0.012, 0.013)], 0.004)
    sole = c.shape_at(lambda x, y, z: np.maximum(np.sqrt((x / 0.034) ** 2 + (z / 0.095) ** 2) - 1, 0) * 0.03 + np.maximum(np.abs(y) - 0.005, 0) - 0.001, (0, 0.037, 0.008), (0.04, 0.01, 0.1), k=0.002)
    heel = c.block((0, 0.026, -0.052), (0.023, 0.013, 0.024), round_=0.004, k=0.002)
    del sole, heel
    f = c.field()
    dark: Coat = Coat(lambda p: p[:, 1] - 0.041, "plastic", rgb("#4a2c1c"), 0.02)
    lay(m, f, 130 if far else 620, "plastic", rgb("#d9d5cb"), [Coat(grown(tongue, 0.001), "plastic", rgb("#b9b3a6"), 0.016, False), dark], far=far, shade=lambda p, n: 0.72 + 0.28 * np.clip(f.at(p + n * 0.012) / 0.012, 0, 1))
    steel = (0.55, 0.55, 0.57, 0)
    m.box((-0.0018, -0.112, 0.0), (0.0018, 0.1, 0.011), "chrome", steel)
    if far:
        return
    m.tube([(0, -0.112, 0.006), (0, -0.119, 0.014), (0, -0.114, 0.021)], [0.002, 0.0025, 0.002], "chrome", 5, steel)
    for y in (-0.055, 0.052):
        m.box((-0.002, y - 0.012, 0.01), (0.002, y + 0.012, 0.034), "chrome", steel)
        m.box((-0.016, y - 0.02, 0.031), (0.016, y + 0.02, 0.034), "chrome", steel)
    # Lacing
    for i, t in enumerate(np.linspace(0, 1, 7)):
        z, y = 0.092 + t * 0.105, -0.035 + 0.05 * min(1, t * 1.8)
        q = f.rest(np.array([[-0.016, z, -y], [0.016, z, -y]]), 6)
        o = f.out(q)
        q = q + o * 0.002
        mid = q.mean(0) + np.array([0, 0.001, 0.0035])
        m.tube([(q[0][0], -q[0][2], q[0][1]), (mid[0], -mid[2], mid[1] + 0.003 * (i % 2)), (q[1][0], -q[1][2], q[1][1])], 0.0021, "cloth_plain", 4, (0.95, 0.94, 0.9, 0))
    for lace in laces:
        m.tube(clay.smooth(lace, (len(lace) - 1) * 5 + 1), 0.0023, "cloth_plain", 5, (0.95, 0.94, 0.9, 0))


def bench_skates() -> Asset:
    a, _, f, _, paint = log_bench("bench_skates", 8, 0.95)
    white = settled(f, 0.125, round_=0.062, lip=0.020, steep=0.95, bumps=0.10, size=0.4, seed=12, ragged=0.026, keep=lambda x, z, y: (y > 0.38) * (1 - 0.42 * np.exp(-(((x - 0.33) / 0.17) ** 2 + ((z - 0.02) / 0.16) ** 2) ** 2)))
    ys = np.arange(0.43, 0.6, 0.002)
    level = lambda x, z: float(ys[np.argmax(white.at(np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], -1)) > 0)])

    def draw(m: Fine, far: bool) -> None:
        lay(m, f, 260 if far else 2000, "bark_maple", (0.5, 0.45, 0.4), paint, far=far)
        snowed(m, f, 150 if far else 1000, white, far)
        for s in (-1, 1):
            drift(m, 0.135, 0.26, 0.10, far, s + 8, at=(s * 0.69, 0, 0))
        k = 1.12
        for i, (x, yaw, roll) in enumerate(((0.275, 14, -3), (0.40, -8, 7))):
            z0 = level(x, 0.0) - 0.012
            m.push((x, 0.01, z0), yaw=yaw, roll=roll, scale=k)
            # Over the bench's edge and down, stiff with frost.
            s = 1 if i else -1
            edge = [(0.012 * s, -0.012, 0.205), (0.05 * s, -0.05, 0.19), (0.06 * s, -0.1, 0.09), (0.05 * s, -0.17, 0.018), (0.055 * s, -0.235, -0.035), (0.06 * s, -0.245, -0.16), (0.05 * s, -0.24, -0.27 - 0.06 * i)]
            two = [(-0.012 * s, -0.012, 0.205), (0.0, -0.06, 0.2), (0.02 * s, -0.12, 0.1), (0.02 * s, -0.17, 0.02), (0.02 * s, -0.238, -0.04), (0.012 * s, -0.25, -0.13), (0.022 * s, -0.243, -0.2)]
            skate(m, far, [edge, two])
            m.pop()
        if not far:
            unseen(m, (0.96, 0.25))
    both(a, draw)
    a.solid_box(-0.97, -0.2, 0.97, 0.2, 0.45)
    return a


PIVOT = 2.32
"""Height of the swings' bar; the seats' own origin lies on it, at x = -0.72 and 0.72."""


def swings() -> Asset:
    """Galvanised pipe under green paint that has worn through where hands and chains go: two frames of legs in cast sockets, a bar between them, snow along whatever is level."""
    a = Asset("swings")

    def draw(m: Fine, far: bool) -> None:
        n = 5 if far else 12
        green, bare, iron = plain("#3f6a52", "metal"), (0.42, 0.42, 0.43, 0.2), plain("#33493d", "metal")
        z = PIVOT + 0.035

        def pipe(p: tuple[float, ...], q: tuple[float, ...], r: float, worn: tuple[float, ...] = ()) -> None:
            """Cut up along its length, so that light falls off along it. worn: where paint has gone, as shares of it."""
            k = 2 if far else 7
            t = np.linspace(0, 1, k)
            m.tube(np.array(p) + t[:, None] * (np.array(q) - p), r, "metal", n, green)
            for w in worn if not far else ():
                c = np.array(p) + w * (np.array(q) - p)
                d = (np.array(q) - p) / np.linalg.norm(np.array(q) - p) * 0.045
                m.tube([c - d, c + d], r + 0.0006, "metal", n, bare, caps=False)
        pipe((-1.72, 0, z), (1.72, 0, z), 0.032, tuple((s * 0.72 + d + 1.72) / 3.44 for s in (-1, 1) for d in (-0.23, 0.23)))
        for s in (-1, 1):
            if not far:
                # The socket the legs and the bar meet in, its set screws, an open end with snow in it.
                m.push((s * 1.63, 0, z), roll=90)
                m.lathe([(0.040, -0.055), (0.043, -0.050), (0.043, 0.050), (0.040, 0.055)], "metal", n, tint=iron)
                m.pop()
                case(m, (s * 1.63 - 0.05, -0.052, z - 0.062), (s * 1.63 + 0.05, 0.052, z + 0.004), 0.010, "metal", iron)
            for y in (-1, 1):
                pipe((s * 1.62, 0.02 * y, PIVOT + 0.03), (s * 1.86, 0.98 * y, -0.12), 0.027, (0.55,) if y < 0 else ())
                if not far:
                    d = np.array((s * 0.24, 0.96 * y, -2.47)) / np.linalg.norm((0.24, 0.96, 2.47))
                    o = np.array((s * 1.62, 0.02 * y, PIVOT + 0.03))
                    m.tube([o + d * 0.02, o + d * 0.03, o + d * 0.15, o + d * 0.155], [0.031, 0.035, 0.035, 0.031], "metal", n, iron, caps=False)
                    c = o + d * 0.10
                    m.tube([c + (0, -0.036, 0), c + (0, -0.046, 0)], 0.007, "metal", 6, (0.30, 0.22, 0.16, 0.4))
                # Snow blown on one side of each leg, and a bank at its foot.
                p = line((s * 1.665, 0.2 * y, PIVOT * 0.83), (s * 1.845, 0.92 * y, 0.02), 4 if far else 14)
                p[:, 2] += 0.022
                if y < 0:
                    ridge(m, p, 0.036, 0.024, far, int(s + 3))
                drift(m, 0.055, 0.24, 0.13, far, int(3 * s + y + 9), at=(s * 1.845, 0.92 * y, 0))
            pipe((s * 1.765, -0.6, 0.85), (s * 1.765, 0.6, 0.85), 0.018, (0.5,))
            if not far:
                for y in (-0.6, 0.6):  # Pressed flat round the leg, a bolt through it.
                    case(m, (s * 1.765 - 0.034, y - 0.034, 0.826), (s * 1.765 + 0.034, y + 0.034, 0.874), 0.010, "metal", iron)
            ridge(m, line((s * 1.765, -0.56, 0.866), (s * 1.765, 0.56, 0.866), 4 if far else 13), 0.044, 0.040, far, 7)
        # Over the swings' hooks it has been shaken off.
        for x0, x1, seed in ((-1.73, -1.00, 1), (-0.90, -0.54, 2), (-0.44, 0.44, 3), (0.54, 0.90, 4), (1.00, 1.73, 5)) if not far else ((-1.73, 1.73, 1),):
            ridge(m, line((x0, 0, PIVOT + 0.056), (x1, 0, PIVOT + 0.056), 6 if far else max(5, round((x1 - x0) * 12))), 0.078, 0.072, far, seed)
        if not far:
            for s in (-1, 1):
                for d in (-0.23, 0.23):
                    m.push((s * 0.72 + d, 0, z), roll=90)
                    m.lathe([(0.033, -0.020), (0.039, -0.017), (0.039, 0.017), (0.033, 0.020)], "metal", 12, tint=(0.4, 0.4, 0.4, 0))
                    m.pop()
                    case(m, (s * 0.72 + d - 0.011, -0.006, PIVOT - 0.012), (s * 0.72 + d + 0.011, 0.006, PIVOT + 0.004), 0.003, "metal", (0.36, 0.36, 0.36, 0.2))
                    m.tube([(s * 0.72 + d, 0.0, PIVOT - 0.004), (s * 0.72 + d, 0.014, PIVOT - 0.014), (s * 0.72 + d, 0.0, PIVOT - 0.026)], 0.005, "metal", 5)
    both(a, draw)
    for s in (-1, 1):
        for y in (-1, 1):
            a.solid_circle((s * 1.84, y * 0.9), 0.08)
    return a


def seat(name: str, snowy: bool) -> Asset:
    """Hangs from its origin, which is on the bar."""
    a = Asset(name)
    drop = PIVOT - 0.5

    def draw(m: Fine, far: bool) -> None:
        for s in (-1, 1):
            n = 5 if far else 74
            p = line((s * 0.23, 0, -0.02), (s * 0.235, 0, -drop), n)
            if far:
                m.tube(p, 0.006, "metal", 3, (0.4, 0.4, 0.42, 0), caps=False)
            else:
                # Links, each a flat ring turned a quarter from the last: two strips waisted in turn.
                m.tube(p, np.where(np.arange(n) % 2, 0.0098, 0.0035), "metal", 4, (0.42, 0.42, 0.44, 0), caps=False)
            if far:
                m.tube([(s * 0.235, 0, -drop + 0.005), (s * 0.235, 0, -drop - 0.03)], 0.011, "metal", 4, (0.35, 0.35, 0.35, 0))
            else:  # A triangle of wire that holds the belt's end between two riveted plates.
                m.tube([(s * 0.235, 0, -drop + 0.012), (s * 0.236, -0.058, -drop - 0.030), (s * 0.236, 0.058, -drop - 0.030), (s * 0.235, 0, -drop + 0.012)], 0.0036, "metal", 5, (0.42, 0.42, 0.43, 0), caps=False)
                m.push((s * 0.222, 0, -drop - 0.030), roll=-s * 24)
                case(m, (-0.020, -0.066, -0.010), (0.020, 0.066, 0.010), 0.004, "metal", (0.36, 0.36, 0.37, 0.2))
                for y in (-0.045, 0.0, 0.045):
                    m.lathe([(0.006, 0.009), (0.004, 0.0125), (0.0005, 0.013)], "metal", 6, (0, y, 0), (0.45, 0.45, 0.46, 0))
                m.pop()

        def strap(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x = (u - 0.5) * 0.47
            sag = 0.055 * (1 - (x / 0.235) ** 2)
            return np.stack([x, (v - 0.5) * 0.15, -drop - 0.02 - sag - 0.006 * (2 * v - 1) ** 2], -1)
        nu, nv = (4, 1) if far else (12, 3)
        m.grid(strap, nu, nv, "rubber", (0.6, 0.6, 0.62, 0))
        m.grid(lambda u, v: strap(1 - u, v) - (0, 0, 0.012), nu, nv, "rubber", (0.5, 0.5, 0.5, 0))
        for v0 in (0.0, 1.0) if not far else ():  # Its edge: as thick as a thumb, worn grey.
            m.grid(lambda u, v, v0=v0: strap(u if v0 == 0 else 1 - u, np.full(len(u), v0)) + np.stack([0 * u, (v0 - 0.5) * 0.006 * np.sin(np.pi * v), -0.012 * (1 - v)], -1), nu, 2, "rubber", (0.85, 0.85, 0.85, 0))
        if snowy:
            def loaf(u: np.ndarray, v: np.ndarray) -> np.ndarray:
                p = strap(0.04 + 0.92 * u, v * 1.06 - 0.03)
                e = np.minimum(np.minimum(u, 1 - u) * 0.45, np.minimum(v, 1 - v) * 0.15) / 0.055
                p[:, 2] += 0.105 * np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1)) * (1 + 0.08 * np.sin(u * 9)) - 0.006 * (e < 1e-6)
                return p
            m.grid(loaf, 5 if far else 16, 4 if far else 9, "snow")
    both(a, draw, 0)
    return a


def swing_seat() -> Asset:
    return seat("swing_seat", False)


def swing_seat_snow() -> Asset:
    return seat("swing_seat_snow", True)


def sled_wood() -> Asset:
    """Slats on steel runners, a rope to pull it by; its nose toward -y."""
    a = Asset("sled_wood")

    def draw(m: Fine, far: bool) -> None:
        red = plain("#a31d1b", "metal")
        m.push((0, 0, -0.004), pitch=1.2)
        for x, w, y0 in ((0, 0.1, -0.52), (-0.1, 0.07, -0.44), (0.1, 0.07, -0.44), (-0.185, 0.07, -0.34), (0.185, 0.07, -0.34)):
            if far:
                m.box((x - w / 2, y0, 0.158), (x + w / 2, 0.55, 0.172), "oak", (0.62, 0.55, 0.45, 0))
            else:
                m.bevel_box((x - w / 2, y0, 0.158), (x + w / 2, 0.55, 0.172), 0.004, "oak", (0.62, 0.55, 0.45, 0))
                m.box((x - w / 2 + 0.008, y0 + 0.02, 0.1724), (x + w / 2 - 0.008, y0 + 0.09, 0.1726), "paint", plain("#8e1c1a", "paint"), skip="blrfk")
        for y in (-0.25, 0.08, 0.42):
            m.box((-0.22, y - 0.02, 0.138), (0.22, y + 0.02, 0.158), "oak", (0.5, 0.42, 0.33, 0))
        for s in (-1, 1):
            path = [(s * 0.2, 0.62, 0.04), (s * 0.2, 0.5, 0.02), (s * 0.2, -0.3, 0.02), (s * 0.2, -0.5, 0.036), (s * 0.19, -0.62, 0.085), (s * 0.175, -0.64, 0.145), (s * 0.15, -0.56, 0.178), (s * 0.14, -0.45, 0.176)]
            m.tube(clay.smooth(path, 7 if far else 20), 0.0085, "metal", 4 if far else 6, red)
            for y in (-0.25, 0.08, 0.42):
                m.tube([(s * 0.2, y - 0.05, 0.015), (s * 0.19, y, 0.14), (s * 0.2, y + 0.05, 0.015)], 0.0065, "metal", 3 if far else 5, red)
        # The bar to steer with.
        m.bevel_box((-0.29, -0.475, 0.176), (0.29, -0.425, 0.194), 0.006, "oak", (0.58, 0.46, 0.34, 0))
        wire(m, [(-0.27, -0.45, 0.19), (-0.24, -0.6, 0.1), (-0.12, -0.82, 0.035), (0.05, -0.95, 0.03), (0.18, -0.8, 0.032), (0.23, -0.62, 0.09), (0.27, -0.45, 0.19)], 0.0055, far, "#8f7f60", mat="wool")
        # An hour's snow, but for where somebody sat and slid off sideways.
        if far:
            m.snow([(-0.21, 0.05, 0.172), (0.12, 0.02, 0.172), (0.17, 0.52, 0.172), (-0.2, 0.53, 0.172)], 0.05, 0.004, 0.2, 0.012, 4)
        else:
            # It bridges the gaps between them: laid on one board of their outline.
            u, w = np.meshgrid(np.linspace(-0.218, 0.218, 9), np.linspace(-0.51, 0.548, 21), indexing="ij")
            v = np.stack([u, w, np.full(u.shape, 0.1722)], -1).reshape(-1, 3)
            q = [(i * 21 + j, (i + 1) * 21 + j, (i + 1) * 21 + j + 1, i * 21 + j + 1) for i in range(8) for j in range(20) if w[0, j] > np.interp(abs(u[i, 0] + 0.027), (0, 0.045, 0.06, 0.13, 0.15), (-0.52, -0.52, -0.44, -0.44, -0.34))]
            settle(m, v, q, 0.026, 0.026, 0.74, 0.12, 0.06, 6, lambda x, y, z: 1 - 1.3 * np.exp(-(((x - 0.06 - 0.25 * (y - 0.1)) / 0.15) ** 2 + ((y - 0.12) / 0.17) ** 2)) - 1.0 * (np.abs(y + 0.45) < 0.05), wide=0.05)
            ridge(m, line((-0.27, -0.45, 0.192), (0.27, -0.45, 0.192), 8), 0.05, 0.03, far, 3)
        m.pop()
    both(a, draw)
    return a


def sled_plastic() -> Asset:
    """A moulded toboggan, orange-red, half full of snow."""
    a = Asset("sled_plastic")

    def draw(m: Fine, far: bool) -> None:
        red = plain("#c93a1c")

        def at(x: np.ndarray, t: np.ndarray, lift: float = 0.0) -> np.ndarray:
            """x from -1 to 1 across, t from the nose (0) to the tail (1)."""
            y = -0.62 + 1.25 * t
            nose = np.clip((0.3 - t) / 0.3, 0, 1)
            w = 0.225 * (1 - 0.42 * nose**2.2) * (1 - 0.06 * t)
            rim = np.clip((np.abs(x) - 0.72) / 0.28, 0, 1)
            z = 0.012 + 0.2 * nose**2 + 0.095 * rim**1.3 * (1 - 0.3 * nose) + 0.055 * np.clip((t - 0.94) / 0.06, 0, 1) + 0.008 * np.cos(x * 9) * (rim < 0.01) * (nose < 0.6)
            return np.stack([x * w * (1 + 0.1 * rim), y + 0.06 * nose**3, z + lift], -1)
        nu, nv = (6, 7) if far else (22, 26)
        m.grid(lambda u, v: at(u * 2 - 1, v), nu, nv, "plastic", red)
        m.grid(lambda u, v: at(1 - u * 2, v, -0.006), nu, nv, "plastic", red)
        if not far:
            for s in (-1, 1):
                p = at(np.full(24, s * 1.0), np.linspace(0, 1, 24))
                m.tube(p, 0.0075, "plastic", 6, red)
            m.tube(at(np.linspace(-1, 1, 12), np.zeros(12)), 0.0075, "plastic", 6, red)

        def snow(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x, t = (u * 2 - 1) * 0.8, 0.27 + 0.69 * v
            p = at(x, t)
            e = np.minimum(np.minimum(u, 1 - u) * 0.36, np.minimum(v, 1 - v) * 0.8) / 0.09
            p[:, 2] += (0.075 + 0.012 * np.sin(t * 13 + x * 2)) * np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1)) - 0.004
            return p
        m.grid(snow, 5 if far else 14, 6 if far else 20, "snow")
        wire(m, [(-0.09, -0.58, 0.19), (-0.13, -0.72, 0.07), (-0.05, -0.92, 0.012), (0.16, -0.98, 0.012), (0.2, -0.78, 0.03), (0.09, -0.58, 0.19)], 0.004, far, "#c9b848", mat="wool")
    both(a, draw)
    return a


STRAIGHT, BEND = 0.5, 1.2
"""The track's middle: two straights of 1 m at y = -1.2 and 1.2, joined by half circles of 1.2 m; 3.4 by 2.4 m."""
RAIL = 0.062
"""Height of the rails' top over the ground."""


def oval(t: np.ndarray, off: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Points and directions along the track, t from 0 to 1, `off` outside its middle."""
    arc, r = np.pi * BEND, BEND + off
    s = t % 1 * (2 * arc + 4 * STRAIGHT)
    x, y, a = np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)
    k = s < 2 * STRAIGHT
    x[k], y[k], a[k] = s[k] - STRAIGHT, -r, 0
    u = (s - 2 * STRAIGHT) / BEND
    k = (s >= 2 * STRAIGHT) & (u < np.pi)
    x[k], y[k], a[k] = STRAIGHT + r * np.sin(u[k]), -r * np.cos(u[k]), u[k]
    v = s - 2 * STRAIGHT - arc
    k = (v >= 0) & (v < 2 * STRAIGHT)
    x[k], y[k], a[k] = STRAIGHT - v[k], r, np.pi
    u = (v - 2 * STRAIGHT) / BEND
    k = u >= 0
    x[k], y[k], a[k] = -STRAIGHT - r * np.sin(u[k]), r * np.cos(u[k]), np.pi + u[k]
    return np.stack([x, y], -1), a


def train() -> Asset:
    """An oval of toy track on a low ring of boards round the great tree's foot, a fence of pickets, a small station. The trains themselves are train_engine and train_car."""
    a = Asset("train")

    def draw(m: Fine, far: bool) -> None:
        n = 26 if far else 72
        t = np.linspace(0, 1, n + 1)

        def band(o0: float, o1: float, z0: float, z1: float, mat: str, tint: tuple[float, ...]) -> None:
            p, q = oval(t, o0)[0], oval(t, o1)[0]
            v = np.concatenate([np.c_[p, np.full(n + 1, z0)], np.c_[q, np.full(n + 1, z1)]])
            up = o1 > o0
            m.add(v, [((i, i + n + 1, i + n + 2, i + 1) if up else (i, i + 1, i + n + 2, i + n + 1)) for i in range(n)], mat, tint, smooth=True)
        wood = (0.4, 0.31, 0.23, 0.4)
        band(-0.28, 0.30, 0.035, 0.035, "planks", wood)
        for o, s in ((0.30, 1), (-0.28, -1)):
            p = oval(t, o)[0]
            v = np.concatenate([np.c_[p, np.full(n + 1, -0.06)], np.c_[p, np.full(n + 1, 0.035)]])
            m.add(v, [(i, i + 1, i + n + 2, i + n + 1)[::s] for i in range(n)], "paint", plain("#2f5a3a", "paint"), smooth=True)
        # What is left of the snow on the boards: patches, the wood between them swept or melted bare by the lamps above.
        rng = np.random.default_rng(2)
        for o0, o1, many in ((0.075, 0.27, 11), (-0.26, -0.075, 9)):
            for i in range(many):
                t0, long = (i + rng.uniform(-0.3, 0.3)) / many, rng.uniform(0.012, 0.045)
                mid, half = rng.uniform(o0 + 0.04, o1 - 0.04), rng.uniform(0.03, 0.085)
                ph = rng.uniform(0, 6.28, 3)

                def patch(u: np.ndarray, v: np.ndarray, t0: float = t0, long: float = long, mid: float = mid, half: float = half, ph: np.ndarray = ph, o0: float = o0, o1: float = o1) -> np.ndarray:
                    a_, r_ = v * 2 * np.pi, 1 - u
                    r_ = r_ * (1 + 0.2 * np.sin(2 * a_ + ph[0]) + 0.13 * np.sin(5 * a_ + ph[1]))
                    off = np.clip(mid + half * r_ * np.sin(a_), o0, o1)
                    p = np.concatenate([oval(np.array([q]), w)[0] for q, w in zip(t0 + long * r_ * np.cos(a_), off)])
                    return np.c_[p, 0.033 + 0.028 * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1))]
                m.grid(lambda u, v, g=patch: g(u, v), 1 if far else 4, 6 if far else 16, "snow", (0.42, 0.42, 0.43, 0))
        # Rails, sleepers
        for o in (-0.0225, 0.0225) if not far else (0.0,):
            w = 0.0022 if not far else 0.02
            band(o - w, o + w, RAIL, RAIL, "chrome" if not far else "metal", (0.42, 0.42, 0.42, 0))
            if not far:
                for e, s in ((o - w, -1), (o + w, 1)):
                    p = oval(t, e)[0]
                    v = np.concatenate([np.c_[p, np.full(n + 1, 0.048)], np.c_[p, np.full(n + 1, RAIL)]])
                    m.add(v, [(i, i + 1, i + n + 2, i + n + 1)[::s] for i in range(n)], "metal", (0.35, 0.33, 0.3, 0), smooth=True)
        if not far:
            many = 128
            p, ang = oval(np.arange(many) / many)
            for (x, y), g in zip(p, ang):
                m.push((x, y, 0.035), yaw=np.degrees(g))
                m.box((-0.0085, -0.038, 0), (0.0085, 0.038, 0.013), "wood_raw", (0.3, 0.24, 0.2, 0), skip="b")
                m.pop()
        # Fence
        many = 0 if far else 96
        p, ang = oval(np.arange(max(many, 1)) / max(many, 1), 0.272)
        white = plain("#a8a294", "paint")
        for i in range(many):
            if 5 < i < 9:
                continue  # A gate for small hands.
            m.push((*p[i], 0.035), yaw=np.degrees(ang[i]) + rng.normal(0, 2), roll=rng.normal(0, 2))
            m.box((-0.012, -0.004, 0), (0.012, 0.004, 0.125), "paint", white, skip="b")
            m.poly([(-0.012, -0.004, 0.125), (0.012, -0.004, 0.125), (0, -0.004, 0.142)], "paint", white)
            m.poly([(0.012, 0.004, 0.125), (-0.012, 0.004, 0.125), (0, 0.004, 0.142)], "paint", white)
            m.pop()
        rail_t = np.linspace(9.2 / 96, 1 + 4.8 / 96, 24 if far else 70)
        for z in ((0.1,) if far else (0.075, 0.12)):
            q = oval(rail_t, 0.28)[0]
            v = np.concatenate([np.c_[q, np.full(len(q), z - (0.012 if far else 0.007))], np.c_[q, np.full(len(q), z + (0.012 if far else 0.007))]])
            k = len(q)
            m.add(v, [(i, i + 1, i + k + 1, i + k) for i in range(k - 1)], "paint", white, smooth=True)
            m.add(v, [(i, i + 1, i + k + 1, i + k)[::-1] for i in range(k - 1)], "paint", white, smooth=True)
        # A station the length of a hand, its window lit.
        m.push((0.2, -1.4, 0.035))
        m.box((-0.13, -0.045, 0), (0.13, 0.045, 0.115), "paint", plain("#b08a50", "paint"), skip="b")
        for s in (-1, 1):
            q = [(-0.155, s * 0.075, 0.105), (0.155, s * 0.075, 0.105), (0.155, 0, 0.165), (-0.155, 0, 0.165)]
            m.poly(q if s < 0 else q[::-1], "paint", plain("#6a2420", "paint"))
        m.snow([(-0.155, -0.075, 0.112), (0.155, -0.075, 0.112), (0.155, 0.01, 0.172), (-0.155, 0.01, 0.172)], 0.028, 0.004, 0.1, 0.002)
        m.snow([(-0.155, -0.01, 0.172), (0.155, -0.01, 0.172), (0.155, 0.075, 0.112), (-0.155, 0.075, 0.112)], 0.028, 0.004, 0.1, 0.002)
        for x in (-0.085, 0.0, 0.085):
            for y in (-0.0455, 0.0455):
                q = [(x - 0.017, y, 0.035), (x + 0.017, y, 0.035), (x + 0.017, y, 0.085), (x - 0.017, y, 0.085)]
                m.poly(q if y < 0 else q[::-1], "lit", (1.0, 0.42, 0.1, 0.11))
        m.pop()
    both(a, draw)
    a.lamp("figure", (0.2, -1.4, 0.11), 0.004, (1, 0.42, 0.1), 0.02)
    a.sound("hum", (0, 0, 0.1))
    return a


def truck(m: Fine, y: float, r: float, far: bool, spokes: bool = False) -> None:
    """A pair of wheels on the rails."""
    for s in (-1, 1):
        m.push((s * 0.0225, y, RAIL + r), roll=90 * s)
        m.lathe([(r * 1.1, -0.006), (r, 0.007), (0, 0.007)] if far else [(r * 1.16, -0.006), (r * 1.16, -0.003), (r, -0.002), (r, 0.006), (r * 0.8, 0.007), (r * 0.72, 0.004), (0, 0.005)], "metal", 6 if far else 12, tint=plain("#2a2a2c", "metal") if not spokes else plain("#8e1d1a", "metal"))
        m.pop()


def train_engine() -> Asset:
    """A small black tank engine, red wheels, its lamp lit. Stands on the track: its origin is the ground under it, its nose toward -y, 0.36 m long."""
    a = Asset("train_engine")

    def draw(m: Fine, far: bool) -> None:
        n = 8 if far else 18
        z = RAIL
        black, red, brass = plain("#1a1a1d", "metal"), plain("#a01e1a", "metal"), plain("#c49a45", "metal")
        m.bevel_box((-0.043, -0.165, z + 0.036), (0.043, 0.175, z + 0.048), 0.003, "metal", red)
        m.push((0, -0.15, z + 0.093), pitch=-90)
        # Turned along the boiler: the nose at height 0 of the lathe.
        m.push(scale=(1, 1, 1))
        m.lathe([(0, -0.004), (0.026, -0.003), (0.035, 0.002), (0.0385, 0.008), (0.039, 0.205)][::1], "metal", n, tint=black)
        if not far:
            for h in (0.03, 0.085, 0.14, 0.19):
                m.lathe([(0.0388, h), (0.0405, h + 0.001), (0.0405, h + 0.005), (0.0388, h + 0.006)], "metal", n, tint=brass)
        m.pop()
        m.pop()
        m.lathe([(0.014, 0.125), (0.013, 0.15), (0.0165, 0.168), (0.021, 0.176), (0.019, 0.178), (0.0, 0.168)], "metal", n, (0, -0.115, z), black)
        m.lathe([(0.017, 0.125), (0.017, 0.142), (0.011, 0.151), (0, 0.153)], "metal", n, (0, -0.045, z), brass)
        m.lathe([(0.014, 0.125), (0.014, 0.139), (0.006, 0.147), (0, 0.148)], "metal", n, (0, 0.005, z), black)
        for s in (-1, 1):
            x0, x1 = sorted((s * 0.037, s * 0.05))
            m.box((x0, -0.09, z + 0.048), (x1, 0.045, z + 0.09), "metal", plain("#2c4a38", "metal"))
            # Cab sides with a window each.
            for y0, y1, z0, z1 in ((0.052, 0.16, 0.048, 0.1), (0.052, 0.07, 0.1, 0.14), (0.142, 0.16, 0.1, 0.14), (0.052, 0.16, 0.14, 0.155)):
                x0, x1 = sorted((s * 0.0435, s * 0.047))
                m.box((x0, y0, z + z0), (x1, y1, z + z1), "metal", plain("#2c4a38", "metal"))
        m.box((-0.0435, 0.052, z + 0.048), (0.0435, 0.055, z + 0.155), "metal", plain("#2c4a38", "metal"))

        def roof(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x = (u - 0.5) * 0.112
            return np.stack([x, 0.04 + v * 0.135, z + 0.166 - 3.6 * x * x], -1)
        m.grid(roof, 6, 1, "metal", black)
        m.grid(lambda u, v: roof(1 - u, v) - (0, 0, 0.003), 6, 1, "metal", black)
        m.box((-0.046, 0.158, z + 0.048), (0.046, 0.178, z + 0.098), "metal", black)
        heap(m, (0, 0.168, z + 0.092), (0.034, 0.012), 0.012, far, 1)
        for y in (-0.105, -0.05, 0.005):
            truck(m, y, 0.026, far, True)
        truck(m, 0.115, 0.017, far, True)
        if not far:
            for s in (-1, 1):
                m.box((s * 0.034 - 0.002, -0.112, z + 0.017), (s * 0.034 + 0.002, 0.012, z + 0.023), "chrome")
                m.push((s * 0.032, -0.135, z + 0.03), pitch=-90)
                m.lathe([(0.0, -0.022), (0.012, -0.022), (0.012, 0.022), (0, 0.022)], "metal", 8, tint=black)
                m.pop()
        # Buffer beam, cow-catcher, lamp.
        m.box((-0.046, -0.172, z + 0.022), (0.046, -0.163, z + 0.05), "metal", red)
        if not far:
            for s in np.linspace(-1, 1, 7):
                m.tube([(s * 0.03, -0.172, z + 0.024), (s * 0.018, -0.2, z + 0.004)], 0.0022, "metal", 4, red)
        m.push((0, -0.152, z + 0.146), pitch=90)
        m.lathe([(0.0135, -0.016), (0.0145, 0.004), (0.0125, 0.006)], "metal", 6 if far else 12, tint=brass)
        m.lathe([(0.0125, 0.0035), (0.0, 0.0045)], "lit", 6 if far else 12, tint=(1.0, 0.45, 0.12, 0.35))
        m.pop()
    both(a, draw, 0)
    a.lamp("figure", (0, -0.17, RAIL + 0.146), 0.004, (1, 0.42, 0.1), 0.01)
    return a


def train_car() -> Asset:
    """An open wagon with four small presents in the snow. Same standing as the engine; 0.27 m from coupling to coupling."""
    a = Asset("train_car")

    def draw(m: Fine, far: bool) -> None:
        z = RAIL
        side = plain("#8a2320", "metal")
        m.box((-0.041, -0.115, z + 0.034), (0.041, 0.115, z + 0.042), "metal", plain("#1f1f21", "metal"))
        for lo, hi in (((-0.041, -0.115), (-0.038, 0.115)), ((0.038, -0.115), (0.041, 0.115)), ((-0.038, -0.115), (0.038, -0.112)), ((-0.038, 0.112), (0.038, 0.115))):
            m.box((*lo, z + 0.042), (*hi, z + 0.088), "metal", side, skip="b")
        if not far:
            for y in np.linspace(-0.1, 0.1, 6):
                for s in (-1, 1):
                    x0, x1 = sorted((s * 0.041, s * 0.0435))
                    m.box((x0, y - 0.003, z + 0.036), (x1, y + 0.003, z + 0.088), "metal", plain("#5a1614", "metal"), skip="b")
        m.snow([(-0.0385, -0.1125, z + 0.06), (0.0385, -0.1125, z + 0.06), (0.0385, 0.1125, z + 0.06), (-0.0385, 0.1125, z + 0.06)], 0.022, 0, 0.08, 0.003)
        for x, y, w, d, h, yaw, c, r in ((-0.008, -0.075, 0.04, 0.045, 0.042, 12, "#1f6a3c", "#d8c25a"), (0.006, -0.018, 0.05, 0.036, 0.03, -8, "#d8d2c2", "#a81f1f"), (-0.006, 0.034, 0.036, 0.04, 0.05, 20, "#28458e", "#d9d6cf"), (0.006, 0.083, 0.046, 0.038, 0.034, -14, "#b3262a", "#d8c25a")):
            m.push((x, y, z + 0.066), yaw=yaw)
            m.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", plain(c, "paper"), skip="b")
            if not far:
                q = plain(r, "paper")
                m.box((-0.004, -d / 2 - 0.0006, 0), (0.004, d / 2 + 0.0006, h + 0.0006), "paper", q, skip="b")
                m.box((-w / 2 - 0.0006, -0.004, 0), (w / 2 + 0.0006, 0.004, h + 0.0006), "paper", q, skip="b")
            m.pop()
        for y in (-0.082, -0.052, 0.052, 0.082):
            truck(m, y, 0.014, far)
        for s in (-1, 1):
            m.box((-0.004, min(s * 0.115, s * 0.135), z + 0.026), (0.004, max(s * 0.115, s * 0.135), z + 0.032), "metal", plain("#2a2a2c", "metal"))
    both(a, draw, 0)
    return a


def payphone() -> Asset:
    """A telephone on a pedestal, its hood still lit. The receiver is on its hook: somebody has rung from here tonight and hung up again (docs/ROUND6.md, blue). Three coins are left, and the directory is open. 1990s, no company's."""
    a = Asset("payphone")

    def draw(m: Fine, far: bool) -> None:
        steel, dull, dark, blue = (0.52, 0.52, 0.54, 0.1), (0.40, 0.40, 0.42, 0.2), plain("#1c1d20"), plain("#234a78")
        arc = 1 if far else 3
        soft_ = lambda r: 0.0 if far else r
        rng = np.random.default_rng(4)
        # The post on its bolted foot, in a slab one no longer sees.
        case(m, (-0.09, 0.08, -0.08), (0.09, 0.2, 1.0), soft_(0.009), "metal", (0.32, 0.32, 0.34, 0.2), skip="bt")
        if not far:
            case(m, (-0.15, 0.03, 0.03), (0.15, 0.25, 0.05), 0.004, "metal", (0.28, 0.27, 0.27, 0.4), skip="b")
            for x in (-0.125, 0.125):
                for y in (0.055, 0.225):
                    m.lathe([(0.012, 0.05), (0.012, 0.062), (0.0005, 0.063)], "metal", 6, (x, y, 0), (0.3, 0.27, 0.24, 0.4))
            # A door in the post, for whoever mends it.
            plate(m, rounded(-0.055, 0.30, 0.055, 0.62, 0.012, 2), 0.0775, 0.081, 0.0015, "metal", (0.36, 0.36, 0.38, 0.2), back=False)
            screw(m, 0.0, 0.60, 0.0775, 0.006)
            screw(m, 0.0, 0.32, 0.0775, 0.006, turn=1.4)
        # Hood: a back, two wings of folded steel cut away in front, their outsides clad in blue plastic held by screws.
        case(m, (-0.345, 0.168, 0.98), (0.345, 0.21, 2.03), soft_(0.008), "metal", steel)
        wing = [(0.17, 0.98, 0.012), (-0.02, 1.0, 0.05), (-0.12, 1.16, 0.08), (-0.16, 1.5, 0.2), (-0.2, 1.86, 0.15), (-0.2, 2.03, 0.01), (0.17, 2.03, 0.01)]
        clad = [(0.155, 0.995, 0.010), (-0.013, 1.013, 0.045), (-0.108, 1.166, 0.07), (-0.147, 1.5, 0.2), (-0.187, 1.86, 0.15), (-0.187, 2.02, 0.01), (0.155, 2.02, 0.01)]
        for s in (-1, 1):
            # Turned so that the plate's face looks outward.
            m.push((s * 0.352, 0, 0), yaw=90 * s)
            o = np.array(curved([(s * y, z, r) for y, z, r in wing], 9.0, arc))
            plate(m, o, 0.0, 0.024, 0.0035, "metal", steel)
            q = np.array(curved([(s * y, z, r) for y, z, r in clad], 9.0, arc))
            plate(m, q, -0.0045, 0.001, 0.002, "plastic", blue, back=False) if not far else m.poly([(x_, -0.002, z_) for x_, z_ in (q[::-1] if s > 0 else q)], "plastic", blue)
            if not far:
                for y, z in ((0.13, 1.03), (0.13, 1.5), (0.13, 1.99), (-0.155, 1.99), (-0.12, 1.5), (0.0, 1.05)):
                    screw(m, s * y, z, -0.0045, 0.006, turn=rng.uniform(0, 3))
            m.pop()
        # Its head: a moulded box with the sign set back in a frame.
        case(m, (-0.36, -0.215, 2.14), (0.36, 0.215, 2.155), soft_(0.006), "plastic", blue)
        case(m, (-0.36, -0.17, 2.02), (0.36, 0.215, 2.145), soft_(0.009), "plastic", blue, skip="t")
        if far:
            m.box((-0.36, -0.215, 2.02), (0.36, -0.17, 2.14), "plastic", blue, skip="kt")
        else:
            for lo, hi in (((-0.36, -0.215, 2.02), (0.36, -0.17, 2.042)), ((-0.36, -0.215, 2.128), (0.36, -0.17, 2.146)), ((-0.36, -0.215, 2.036), (-0.318, -0.17, 2.134)), ((0.318, -0.215, 2.036), (0.36, -0.17, 2.134))):
                case(m, lo, hi, 0.005, "plastic", blue, skip="k")
        glow = (1.0, 0.6, 0.27)
        m.poly([(-0.32, -0.16, 2.018), (-0.32, 0.15, 2.018), (0.32, 0.15, 2.018), (0.32, -0.16, 2.018)], "lit", (*glow, 0.32))
        # The sign: a milky strip, brightest where the tube behind it runs, a receiver's outline on it.
        xs, sy = np.linspace(-0.32, 0.32, 3 if far else 9), -0.2155 if far else -0.200
        v = np.array([(x, sy, z) for z in (2.038, 2.085, 2.132) for x in xs])
        k = len(xs)
        much = np.array([(0.075, 0.13, 0.085)[j] * (1 - 0.45 * abs(x / 0.32) ** 3) for j in range(3) for x in xs])
        m.add(v, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(2) for i in range(k - 1)], "lit", np.c_[np.tile((0.9, 0.56, 0.27), (len(v), 1)), much], smooth=True)
        if not far:
            m.tube([(0.1 * np.sin(q), -0.2025, 2.057 + 0.05 * np.cos(q)) for q in np.linspace(-1.25, 1.25, 9)], [0.0135, 0.0115, 0.0085, 0.0075, 0.0075, 0.0075, 0.0085, 0.0115, 0.0135], "plastic", 9, dark)
            for s in (-1, 1):
                case(m, (s * 0.095 - 0.021, -0.209, 2.052), (s * 0.095 + 0.021, -0.196, 2.078), 0.005, "plastic", dark)
        # The set: a cast box in two parts with a dark seam between them, a steel face on it.
        case(m, (-0.125, 0.034, 1.415), (0.125, 0.175, 1.79), soft_(0.0095), "metal", (0.20, 0.20, 0.215, 0.1), skip="k")
        case(m, (-0.128, 0.028, 1.20), (0.128, 0.175, 1.408), soft_(0.0095), "metal", (0.20, 0.20, 0.215, 0.1), skip="k")
        if far:
            m.box((-0.11, 0.027, 1.43), (0.11, 0.034, 1.775), "metal", steel, skip="k")
            m.box((-0.01, 0.024, 1.46), (0.09, 0.028, 1.57), "metal", (0.16, 0.16, 0.17, 0), skip="k")
        else:
            plate(m, rounded(-0.112, 1.428, 0.112, 1.777, 0.010, 2), 0.0295, 0.036, 0.0018, "metal", (0.50, 0.50, 0.52, 0.15), back=False)
            for x in (-0.102, 0.102):
                for z in (1.438, 1.767):
                    screw(m, x, z, 0.0295, 0.0042, turn=rng.uniform(0, 3))
            # Keys in a sunken field, worn bright, their figures gone from half of them.
            plate(m, rounded(-0.018, 1.450, 0.092, 1.592, 0.006, 2), 0.0285, 0.031, 0.0008, "metal", (0.13, 0.13, 0.14, 0), back=False)
            for r in range(4):
                for c in range(3):
                    x, z = -0.008 + c * 0.033, 1.458 + r * 0.033
                    case(m, (x, 0.0205, z), (x + 0.026, 0.030, z + 0.026), 0.003, "metal", (0.66, 0.66, 0.68, 0) if (r, c) != (2, 1) else (0.78, 0.78, 0.8, 0), skip="k")
                    if rng.uniform() < 0.8:
                        m.poly([(x + 0.010, 0.0202, z + 0.007), (x + 0.0135, 0.0202, z + 0.007), (x + 0.0135, 0.0202, z + 0.019), (x + 0.010, 0.0202, z + 0.019)], "rubber", (0.4, 0.4, 0.4, 0))
            # A card behind a pane: how it is done, in lines too small to read, and a number to ring if somebody is hurt.
            ink, cream = plain("#4a463e", "paper"), plain("#cfc9b8", "paper")
            sticker(m, 0.037, 1.665, 0.0295, 0.118, 0.112, cream, [(0.08, 0.80, 0.92, 0.93, plain("#234a78", "paper")), *((0.08, 0.66 - 0.085 * i, 0.08 + w, 0.69 - 0.085 * i, ink) for i, w in enumerate((0.8, 0.62, 0.78, 0.7, 0.45))), (0.08, 0.08, 0.92, 0.2, plain("#a8342a", "paper"))])
            # Where the coin goes in, the lever that gives it back, where it falls out, the lock.
            plate(m, rounded(0.040, 1.732, 0.098, 1.768, 0.008, 2), 0.025, 0.031, 0.002, "chrome", (0.46, 0.46, 0.47, 0), back=False)
            m.box((0.0665, 0.0243, 1.738), (0.0700, 0.0252, 1.762), "rubber", (0.12, 0.12, 0.12, 0), skip="k")
            case(m, (-0.006, 0.014, 1.742), (0.022, 0.030, 1.756), 0.003, "chrome", (0.46, 0.46, 0.47, 0), skip="k")
            plate(m, rounded(-0.030, 1.222, 0.066, 1.305, 0.010, 2), 0.0235, 0.030, 0.002, "metal", (0.46, 0.46, 0.48, 0.1), back=False)
            m.box((-0.016, 0.0225, 1.234), (0.052, 0.0238, 1.290), "rubber", (0.12, 0.12, 0.12, 0), skip="k")
            m.push((0, 0.0215, 1.291), pitch=-9)
            case(m, (-0.015, 0.0, -0.05), (0.051, 0.003, 0.0), 0.0012, "metal", (0.40, 0.40, 0.42, 0.1), skip="k")
            m.pop()
            m.push((-0.085, 0.028, 1.35), pitch=90)
            m.lathe([(0.017, 0.0), (0.016, 0.004), (0.011, 0.0055), (0.010, 0.003), (0.0005, 0.0035)], "chrome", 11, tint=(0.40, 0.40, 0.42, 0))
            m.pop()
            for x, z in ((-0.115, 1.212), (0.115, 1.212), (-0.115, 1.396), (0.115, 1.396)):
                screw(m, x, z, 0.028, 0.0045, turn=rng.uniform(0, 3))
            # The hook: a cradle with two horns.
            plate(m, rounded(-0.106, 1.60, -0.042, 1.745, 0.012, 2), 0.027, 0.031, 0.001, "plastic", dark, back=False)
            case(m, (-0.100, 0.002, 1.700), (-0.048, 0.030, 1.712), 0.004, "chrome", (0.44, 0.44, 0.45, 0))
            for x in (-0.096, -0.052):
                m.tube([(x, 0.012, 1.706), (x, 0.001, 1.712), (x, -0.004, 1.728)], 0.0045, "chrome", 5, (0.44, 0.44, 0.45, 0))
            # What people have left on it: a round sticker, half of another, a name scratched in the steel.
            sticker(m, -0.235, 1.62, 0.168, 0.10, 0.065, plain("#c8b23a", "paper"), [(0.1, 0.55, 0.9, 0.8, plain("#22242a", "paper")), (0.1, 0.2, 0.6, 0.4, plain("#a8342a", "paper"))], 0.16, 0.3)
            sticker(m, 0.262, 1.36, 0.168, 0.07, 0.07, plain("#d4d0c4", "paper"), [(0.15, 0.4, 0.85, 0.62, plain("#2f6a5a", "paper"))], -0.3, 0.5)
            for x0, z0, x1, z1 in ((-0.25, 1.40, -0.235, 1.45), (-0.235, 1.45, -0.222, 1.402), (-0.245, 1.42, -0.227, 1.424), (-0.208, 1.40, -0.206, 1.448), (-0.206, 1.448, -0.188, 1.436), (-0.188, 1.436, -0.205, 1.424), (-0.205, 1.424, -0.186, 1.40)):
                d = np.array((x1 - x0, z1 - z0))
                w = np.array((-d[1], d[0])) / np.linalg.norm(d) * 0.0011
                m.poly([(x0 + w[0], 0.1674, z0 + w[1]), (x0 - w[0], 0.1674, z0 - w[1]), (x1 - w[0], 0.1674, z1 - w[1]), (x1 + w[0], 0.1674, z1 + w[1])], "metal", (0.85, 0.85, 0.88, 0))
        # The receiver hangs by its ear on the two horns, the mouthpiece against the steel.
        m.push((-0.074, -0.012, 1.52))
        n = 5 if far else 13
        m.tube([(0, 0.004, -0.018), (0, -0.004, 0.02), (0, -0.0095, 0.07), (0, -0.0095, 0.15), (0, -0.004, 0.20), (0, 0.004, 0.238)][:: 5 if far else 1], 0.014 if far else [0.017, 0.0165, 0.0135, 0.0135, 0.0165, 0.017], "plastic", n, dark)
        for z in (-0.005, 0.225):
            m.push((0, 0.038, z), pitch=90)
            m.lathe([(0.0005, 0.0), (0.027, 0.0), (0.0285, 0.02), (0.0005, 0.05)] if far else [(0.0005, 0.004), (0.020, 0.004), (0.022, 0.0), (0.0275, 0.0005), (0.0295, 0.006), (0.0287, 0.016), (0.0268, 0.024), (0.0232, 0.033), (0.0175, 0.042), (0.009, 0.048), (0.0005, 0.050)], "plastic", 6 if far else 18, tint=dark)
            if not far:
                for q in np.arange(6) * np.pi / 3:
                    m.poly([(0.011 * np.cos(q) + 0.002 * np.cos(t), 0.011 * np.sin(q) + 0.002 * np.sin(t), 0.0036) for t in np.arange(5)[::-1] * 2 * np.pi / 5], "rubber", (0.1, 0.1, 0.1, 0))
            m.pop()
        m.pop()
        coil = clay.smooth([(0.09, 0.03, 1.26), (0.08, -0.015, 1.18), (0.03, -0.045, 1.115), (-0.035, -0.05, 1.125), (-0.07, -0.035, 1.25), (-0.074, -0.016, 1.502)], 6 if far else 40)
        m.tube(coil, 0.0055 if far else np.where(np.arange(40) % 2, 0.0066, 0.005), "chrome", 4 if far else 6, (0.4, 0.4, 0.42, 0))
        # Shelf with a turned-up lip and the directory's binder.
        case(m, (-0.325, -0.09, 1.030), (0.325, 0.17, 1.052), soft_(0.005), "metal", steel)
        if not far:
            case(m, (-0.325, -0.098, 1.022), (0.325, -0.084, 1.062), 0.005, "metal", dull)
        m.push((0.17, 0.045, 1.052), yaw=8)
        m.box((-0.125, -0.1, 0), (0.125, 0.1, 0.006), "plastic", dark, skip="b")
        for q in (-1, 1):  # Open, its leaves rounded up toward the fold.
            m.grid(lambda u, v, q=q: np.stack([q * (0.118 * (u if q > 0 else 1 - u)), -0.092 + 0.184 * v, 0.008 + 0.024 * np.sin(np.clip(1 - (u if q > 0 else 1 - u), 0, 1) ** 0.6 * np.pi * 0.62)], -1), 2 if far else 6, 1, "paper", plain("#b9b39c", "paper"))
        if not far:
            for k in range(9):
                for q in (-0.106, 0.018, 0.066):
                    m.box((q, -0.075 + 0.0175 * k, 0.0318), (q + 0.034, -0.07 + 0.0175 * k, 0.0324), "paper", plain("#6d685c", "paper"), skip="blrfk")
        m.pop()
        if not far:
            for x, y, z, col in ((-0.2, 0.02, 0, "#b9b6ae"), (-0.196, 0.024, 0.002, "#a9a69e"), (-0.15, 0.045, 0, "#b07a4a")):
                m.lathe([(0.0125, 0.0), (0.0125, 0.002), (0.0, 0.002)], "metal", 11, (x, y, 1.0525 + z), plain(col, "metal"))
        # Snow on its roof, blown a hand deeper to the back; a wedge drifted onto the shelf; a bank round its foot.
        cap(m, rounded(-0.36, -0.215, 0.36, 0.215, 0.02, 2), 2.153, 0.13, far, 3, 0.022, (0.12, 0.25))
        cap(m, np.array([(-0.31, -0.08), (-0.02, -0.08), (-0.08, -0.03), (-0.31, 0.0)]), 1.050, 0.024, far, 5, 0.004, bites=0.4)
        drift(m, (0.09, 0.06), 0.34, 0.15, far, 12, 0.6, at=(0, 0.14, 0))
        if not far:
            unseen(m, (0.36, 0.26))
    both(a, draw)
    a.lamp("porch", (0, -0.02, 1.98), 0.3, (1, 0.58, 0.25), 0.1)
    a.solid_box(-0.36, -0.2, 0.36, 0.24)
    a.sound("hum", (0, 0, 2.0))
    return a


def hydrant() -> Asset:
    """Cast iron: a barrel with a flange and its bolts, a domed bonnet with a square nut, two hose caps and the big one for the engine, chains. Red over older red, rust where the bolts sit."""
    a = Asset("hydrant")

    def draw(m: Fine, far: bool) -> None:
        red, pale, rust = np.array(plain("#a4231b", "paint")), np.array(plain("#c4bfae", "paint")), np.array((0.20, 0.095, 0.05, 0.5))
        n = 9 if far else 27
        rng = np.random.default_rng(2)

        m.push((0, 0, -0.03), yaw=8)
        if far:
            m.lathe([(0.105, 0), (0.10, 0.50), (0.125, 0.51), (0.125, 0.55)], "paint", n, tint=tuple(red))
            m.lathe([(0.125, 0.55), (0.11, 0.60), (0.07, 0.68), (0.03, 0.71), (0.03, 0.75), (0.0005, 0.75)], "paint", n, tint=tuple(pale))
        else:
            # One smooth skin for each cast part; where two meet there is a step.
            m.lathe([(0.150, 0.03), (0.152, 0.036), (0.152, 0.056), (0.148, 0.061), (0.106, 0.064), (0.101, 0.074)], "paint", n, tint=tuple(red * 0.8))
            m.lathe([(0.101, 0.074), (0.0985, 0.10), (0.0985, 0.28), (0.103, 0.30), (0.103, 0.325), (0.0985, 0.345), (0.0985, 0.478), (0.104, 0.494)], "paint", n, tint=tuple(red))
            m.lathe([(0.104, 0.494), (0.136, 0.500), (0.139, 0.505), (0.139, 0.522), (0.136, 0.526)], "paint", n, tint=tuple(red * 0.95))
            m.lathe([(0.134, 0.528), (0.137, 0.531), (0.137, 0.546), (0.133, 0.551), (0.112, 0.555), (0.108, 0.575), (0.098, 0.610), (0.078, 0.640), (0.050, 0.660), (0.036, 0.666), (0.034, 0.684), (0.030, 0.690)], "paint", n, tint=tuple(pale))
            m.lathe([(0.030, 0.690), (0.0005, 0.691)], "paint", n, tint=tuple(pale))
            # Bolts through both flanges, and those at the foot.
            for i in range(8):
                t = (i + 0.5) * np.pi / 4
                for r, z0, z1 in ((0.123, 0.548, 0.560), (0.123, 0.488, 0.502), (0.131, 0.060, 0.072)):
                    m.lathe([(0.0105, z0), (0.0105, z1), (0.0005, z1 + 0.002)], "metal", 6, (r * np.cos(t), r * np.sin(t), 0), tuple(rust * rng.uniform(0.8, 1.5)))
            # Four ribs over the bonnet.
            for i in range(4):
                t = i * np.pi / 2 + 0.4
                p = np.array([(r * np.cos(t), r * np.sin(t), z) for r, z in ((0.110, 0.575), (0.099, 0.613), (0.079, 0.643), (0.050, 0.664))])
                m.tube(p, 0.006, "paint", 5, tuple(pale))
        # The nut on top, five-sided as only the brigade's key fits.
        m.lathe([(0.021, 0.688), (0.019, 0.722), (0.015, 0.727), (0.0005, 0.727)], "paint", 5, tint=tuple(pale * 0.9))

        def outlet(yaw: float, r: float, z: float, tint: np.ndarray, seed: int) -> None:
            m.push((0, 0, z), yaw=yaw)
            m.push((0, -0.085, 0), pitch=90)
            k = 7 if far else 20 if r > 0.05 else 16
            if far:
                m.lathe([(r * 1.1, 0.0), (r * 1.1, 0.075), (r * 0.4, 0.085), (0.0005, 0.10)], "paint", k, tint=tuple(tint))
            else:
                m.lathe([(r * 1.22, -0.01), (r * 1.22, 0.020), (r * 1.17, 0.025), (r * 1.02, 0.026)], "paint", k, tint=tuple(red * 0.95))
                # The cap has lugs one can get a grip on: every other pair of corners stands out.
                m.lathe([(r * 1.02, 0.028), (r * 1.15, 0.030), (r * 1.17, 0.034), (r * 1.17, 0.056), (r * 1.10, 0.064), (r * 0.55, 0.070), (r * 0.36, 0.073)], "paint", k, tint=tuple(tint))
                m.lathe([(r * 0.36, 0.073), (r * 0.33, 0.096), (r * 0.27, 0.100), (0.0005, 0.100)], "paint", 5, tint=tuple(tint * 0.9))
                for i in range(4):
                    t = i * np.pi / 2 + seed
                    m.push(yaw=np.degrees(t))
                    case(m, (r * 1.10, -0.010, 0.034), (r * 1.30, 0.010, 0.056), 0.004, "paint", tuple(tint), skip="lb")
                    m.pop()
            m.pop()
            m.pop()
        outlet(0, 0.058, 0.395, red, 1)
        outlet(90, 0.037, 0.412, red, 2)
        outlet(-90, 0.037, 0.412, red, 3)
        if not far:
            # Chains that keep the caps from being lost.
            for yaw, r in ((0, 0.075), (90, 0.05), (-90, 0.05)):
                m.push((0, 0, 0.395), yaw=yaw)
                p = clay.smooth([(0.03, -0.103, -0.03), (0.055 + r * 0.3, -0.118, -0.10), (0.05 + r * 0.2, -0.14, -0.13), (r * 0.72, -0.140, -0.035)], 17)
                m.tube(p, np.where(np.arange(17) % 2, 0.0052, 0.0022), "metal", 4, tuple(rust * 1.6), caps=False)
                m.pop()
        m.pop()
        # Snow: a tall cap on the bonnet that follows its dome, small ones on the caps, a bank round its foot.
        r = 0.112
        k = 8 if far else 17
        t = np.arange(k + 1) / k * 2 * np.pi
        rows = []
        for q, z in ((0.74, 0.640), (0.90, 0.636), (0.95, 0.655), (0.88, 0.692), (0.68, 0.728), (0.38, 0.750), (0.0, 0.757)) if not far else ((0.78, 0.630), (0.95, 0.655), (0.70, 0.725), (0.0, 0.757)):
            w = 1 + (0.05 * np.sin(2 * t + 1) + 0.04 * np.sin(5 * t)) * min(q, 1)
            rows.append(np.stack([r * q * w * np.cos(t) + 0.006 * z, r * q * w * np.sin(t), z - 0.03 + 0.012 * np.sin(t + 0.6) * (z > 0.6) + 0.010 * np.sin(3 * t + 2) * (z < 0.6)], -1))
        v = np.vstack(rows)
        m.add(v, [(i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j + 1, (i + 1) * (k + 1) + j) for i in range(len(rows) - 1) for j in range(k)], "snow", uv=v[:, :2] + v[:, 2:], smooth=True)
        if not far:
            for yaw, r_, z, o in ((8, 0.066, 0.427, 0.126), (98, 0.043, 0.419, 0.126), (-82, 0.043, 0.419, 0.126)):
                m.push((0, 0, 0), yaw=yaw)
                heap(m, (0, -o, z), (r_ * 0.66, 0.026), 0.034, far, int(o * 100) + int(yaw), 0.8, 12)
                m.pop()
        drift(m, 0.13, 0.30, 0.13, far, 5)
        # The rod that shows the plough where it is.
        m.tube([(0.13, 0.1, 0), (0.15, 0.11, 0.8), (0.165, 0.12, 1.45)], 0.006, "plastic", 4 if far else 6, plain("#c8641a"))
        if not far:
            for z0, z1 in ((1.18, 1.25), (1.32, 1.39)):
                m.tube([(0.15 + (z0 - 0.8) * 0.023, 0.11 + (z0 - 0.8) * 0.0154, z0), (0.15 + (z1 - 0.8) * 0.023, 0.11 + (z1 - 0.8) * 0.0154, z1)], 0.0068, "plastic", 6, plain("#dcd8cc"))
    both(a, draw)
    a.solid_circle((0, 0), 0.2, 0.75)
    return a


def birdbath() -> Asset:
    """Cast stone, sixty winters old: a stepped foot, a fluted shaft thick enough to hold it up, a heavy bowl with a rolled rim that has lost some pieces; a cushion of snow, and the marks of one bird."""
    a = Asset("birdbath")

    def draw(m: Fine, far: bool) -> None:
        n = 9 if far else 42
        foot = [(0.21, -0.06), (0.212, 0.035), (0.198, 0.05), (0.165, 0.056), (0.16, 0.085), (0.125, 0.105)]
        shaft = [(0.104, 0.15), (0.092, 0.3), (0.09, 0.42), (0.104, 0.52)]
        bowl = [(0.128, 0.55), (0.12, 0.575), (0.19, 0.61), (0.262, 0.665), (0.289, 0.70), (0.301, 0.725), (0.299, 0.75), (0.28, 0.762), (0.25, 0.74)]
        many = [*foot, *shaft, *bowl]

        def worn(t: np.ndarray, z: np.ndarray) -> np.ndarray:
            out = 0.0035 * np.sin(3 * t + z * 11) + 0.0025 * np.sin(7 * t - z * 23)
            out -= 0.009 * (0.5 + 0.5 * np.cos(t * 6)) * np.exp(-(((z - 0.34) / 0.17) ** 4))
            for at, h, wide, deep in ((-1.15, 0.752, 0.20, 0.020), (-2.4, 0.740, 0.26, 0.012), (0.9, 0.755, 0.22, 0.016), (-0.7, 0.045, 0.16, 0.022), (2.2, 0.05, 0.3, 0.015)):
                d = (t - at + np.pi) % (2 * np.pi) - np.pi
                out -= deep * np.exp(-((d / wide) ** 2) - ((z - h) / 0.03) ** 4)
            return out

        def stone(t: np.ndarray, z: np.ndarray, r: np.ndarray) -> np.ndarray:
            # Pale where rain washes it, black with moss under the bowl, in the flutes and near the ground; fresh stone in the breaks.
            wet = np.exp(-(((z - 0.6) / 0.05) ** 2)) + 0.6 * np.exp(-(((z - 0.1) / 0.06) ** 2)) + 0.5 * (0.5 + 0.5 * np.cos(t * 6)) * (abs(z - 0.34) < 0.17)
            run = np.clip(np.sin(t * 5 + 1) * np.sin(t * 11), 0, 1) * (z > 0.6)
            k = 0.62 * (1 - 0.55 * np.clip(wet, 0, 1)) * (1 - 0.35 * run)
            fresh = np.clip((-worn(t, z) - 0.008) / 0.008, 0, 1) * (abs(z - 0.34) > 0.2)
            k = k * (1 - fresh) + 0.85 * fresh
            return np.stack([k, k * 0.985, k * (0.9 - 0.08 * np.clip(wet, 0, 1))], -1)
        turned(m, [many[i] for i in (0, 1, 4, 6, 9, 11, 13, 15, 17)] if far else many, "concrete", n, stone, worn)
        rng = np.random.default_rng(4)

        def bun(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            t, q = u * 2 * np.pi, 1 - v
            # Its edge lies within the stone of the rim, also where that has lost a piece.
            r = q**0.8 * (0.277 + 0.004 * np.sin(2 * t + 1) + 0.003 * np.sin(5 * t))
            # Blown a little to one side.
            z = 0.722 + 0.155 * np.clip(1 - q**3.4, 0, 1) ** 0.55 * (1 + 0.09 * np.cos(t - 0.8) * q)
            for x, y in ((-0.05, -0.1), (-0.015, -0.055), (0.035, -0.02), (0.07, 0.04)):
                z = z - 0.018 * np.exp(-(((r * np.cos(t) - x) / 0.016) ** 2 + ((r * np.sin(t) - y) / 0.02) ** 2))
            return np.stack([r * np.cos(t), r * np.sin(t), z], -1)
        first = len(m.faces)
        m.grid(bun, 9 if far else 32, 4 if far else 9, "snow")
        combed(m, first)
        for _ in range(3 if far else 6):
            t = rng.uniform(0, 6.28)
            icicle(m, (0.288 * np.cos(t), 0.288 * np.sin(t), 0.708), rng.uniform(0.02, 0.09), 0.006, 3 if far else 5)
    both(a, draw)
    a.solid_circle((0, 0), 0.21, 0.85)
    return a


ASSETS = [hut, bench_skates, bench_log, swings, swing_seat, swing_seat_snow, sled_wood, sled_plastic, train, train_engine, train_car, payphone, hydrant, birdbath]
