"""What stands in the park: the warming hut, benches, swings, sleds, the toy train under the tree, the telephone, and a few things of stone and iron."""

from __future__ import annotations

from shape import (
    Asset,
    Coat,
    Fine,
    Sculpt,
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
from things import heap, icicle, line, log, ridge, scanned, turned, wire

RED_BROWN = (0.66, 0.225, 0.15, 0.3)


def hut() -> Asset:
    """Where one laces one's skates: 4 by 3 m of red-brown boards, a stove going, a lantern in its one window. Nobody in it, mittens drying."""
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
        t = RED_BROWN
        wall_front(m, 0, -1, "planks", t)
        for s in (-1, 1):
            q = [(s * W, 0, 0), (s * W, D, 0), (s * W, D, H), (s * W, D / 2, peak), (s * W, 0, H)]
            m.poly(q if s > 0 else q[::-1], "planks", t)
        m.poly([(W, D, 0), (-W, D, 0), (-W, D, H), (W, D, H)], "planks", t)
        # Battens
        if not far:
            for x in np.arange(-W + 0.02, W + 0.01, 0.248):
                for z0, z1 in ([(0, H)] if not (door[0] - 0.05 < x < door[1] + 0.05 or win[0] - 0.05 < x < win[1] + 0.05) else [(door[3] + 0.08, H)] if x < 0 else [(0, win[2] - 0.08), (win[3] + 0.08, H)]):
                    k = rng.uniform(0.85, 1.12)
                    m.box((x - 0.022, -0.02, z0), (x + 0.022, 0, z1), "wood_raw", (t[0] * 1.1 * k, t[1] * 1.1 * k, t[2] * 1.1 * k, 0), skip="kbt")
            for s in (-1, 1):
                for y in np.arange(0.02, D + 0.01, 0.248):
                    x0, x1 = sorted((s * W, s * (W + 0.02)))
                    k = rng.uniform(0.85, 1.12)
                    m.box((x0, y - 0.022, 0), (x1, y + 0.022, H + (D / 2 - abs(y - D / 2)) * slope), "wood_raw", (t[0] * 1.1 * k, t[1] * 1.1 * k, t[2] * 1.1 * k, 0), skip="bt" + ("l" if s > 0 else "r"))
        for x in (-W, W):
            m.box((x - 0.05, -0.035, 0), (x + 0.05, 0.05, H), "wood_raw", (0.3, 0.12, 0.09, 0), skip="bt")
        # Roof boards, rafters' ends, the barge boards.
        for s in (-1, 1):
            y0, y1 = (-over, D / 2) if s < 0 else (D + over, D / 2)
            z0 = H - over * slope
            q = [(-W - 0.3, y0, z0), (W + 0.3, y0, z0), (W + 0.3, y1, peak), (-W - 0.3, y1, peak)]
            up = [(x, y, z + 0.05) for x, y, z in q]
            m.poly(up if s < 0 else up[::-1], "shingle")
            m.poly(q[::-1] if s < 0 else q, "planks", (0.3, 0.2, 0.15, 0))
            e = [q[0], q[1], up[1], up[0]]
            m.poly(e if s < 0 else e[::-1], "wood_raw", (0.3, 0.13, 0.1, 0))
            for x, i in ((-W - 0.3, 0), (W + 0.3, 1)):
                b = [q[i], q[3 - i], up[3 - i], up[i]]
                low = [(p[0], p[1], p[2] - 0.09 * (j < 2)) for j, p in enumerate(b)]
                m.poly(low if (s < 0) == (i == 1) else low[::-1], "wood_raw", (0.3, 0.13, 0.1, 0))
                m.poly(low[::-1] if (s < 0) == (i == 1) else low, "wood_raw", (0.3, 0.13, 0.1, 0))
            if not far:
                for x in np.arange(-W + 0.1, W, 0.62):
                    m.push((x, y0, z0), pitch=np.degrees(np.arctan(slope)) * (1 if s < 0 else -1))
                    m.box((-0.025, 0.02 if s < 0 else -over - 0.05, -0.1), (0.025, over + 0.05 if s < 0 else -0.02, -0.002), "wood_raw", (0.3, 0.13, 0.1, 0))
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
        n = 7 if far else 14
        m.tube([(px, py, 1.0), (px, py, pz + 0.75)], 0.075, "metal", n, (0.16, 0.15, 0.15, 0.5), caps=False)
        m.lathe([(0.17, 0.0), (0.12, 0.05), (0.078, 0.09)], "metal", n, (px, py, pz + 0.0), (0.2, 0.19, 0.19, 0.5))
        m.lathe([(0.0, 0.0), (0.14, 0.0), (0.145, 0.015), (0.0, 0.085)], "metal", n, (px, py, pz + 0.80), (0.2, 0.18, 0.17, 0.5))
        heap(m, (px, py, pz + 0.83), 0.13, 0.09, far, 3)
        # Door: boards with a Z, not quite shut in summer, latched now.
        m.poly([(door[0], 0.02, 0), (door[1], 0.02, 0), (door[1], 0.02, door[3]), (door[0], 0.02, door[3])], "planks", (0.34, 0.2, 0.13, 0.3))
        frame = (0.62, 0.55, 0.45, 0.3)
        for x0, x1, z0, z1 in ((door[0] - 0.08, door[0], 0, door[3] + 0.08), (door[1], door[1] + 0.08, 0, door[3] + 0.08), (door[0], door[1], door[3], door[3] + 0.08)):
            m.box((x0, -0.035, z0), (x1, 0.02, z1), "trim", frame, skip="k")
        if not far:
            for z in (0.32, 1.62):
                m.box((door[0] + 0.02, -0.008, z), (door[1] - 0.02, 0.02, z + 0.12), "wood_raw", (0.36, 0.2, 0.13, 0))
            m.poly([(door[0] + 0.04, -0.006, 0.44), (door[0] + 0.17, -0.006, 0.44), (door[1] - 0.04, -0.006, 1.62), (door[1] - 0.17, -0.006, 1.62)], "wood_raw", (0.36, 0.2, 0.13, 0))
            m.box((door[1] - 0.14, -0.03, 0.98), (door[1] - 0.05, 0.0, 1.01), "metal", (0.2, 0.2, 0.2, 0))
            m.tube([(door[1] - 0.12, -0.012, 0.86), (door[1] - 0.12, -0.05, 0.9), (door[1] - 0.12, -0.05, 1.08), (door[1] - 0.12, -0.012, 1.12)], 0.008, "metal", 5, (0.2, 0.2, 0.2, 0))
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
                m.lathe([(0.036, 0.0), (0.04, 0.01), (0.04, 0.09), (0.035, 0.09), (0.034, 0.02), (0, 0.02)], "plastic", 10, (x, y, 0.82), plain(col))
                m.tube([(x - 0.039, y, 0.89), (x - 0.066, y, 0.875), (x - 0.062, y, 0.845), (x - 0.039, y, 0.838)], 0.005, "plastic", 5, plain(col))
            # A line of mittens, and a scarf over it.
            rope = line((0.0, 1.0, 1.98), (1.9, 1.15, 1.95), 9)
            rope[:, 2] -= 0.09 * np.sin(np.linspace(0, np.pi, 9))
            m.tube(rope, 0.0035, "cloth_plain", 4)
            for i, col in ((2, "#a02525"), (3, "#a02525"), (5, "#2c5a86"), (6, "#c9a23a")):
                x, y, z = rope[i]
                m.push((x, y, z - 0.19), yaw=rng.uniform(-25, 25))
                m.lathe([(0.0, 0.0), (0.03, 0.01), (0.045, 0.05), (0.043, 0.1), (0.034, 0.13), (0.038, 0.19), (0.0, 0.19)], "wool", 9, tint=plain(col, "wool"))
                m.tube([(0.035, 0, 0.11), (0.062, 0, 0.085), (0.064, 0, 0.055)], [0.018, 0.016, 0.008], "wool", 6, plain(col, "wool"))
                m.pop()
            # Benches along the walls and hooks.
            m.box((-0.3, D - 0.42, 0.42), (W - 0.05, D - 0.06, 0.47), "wood_raw", (0.5, 0.38, 0.27, 0))
            for x in (0.0, 0.75, 1.5):
                m.box((x, D - 0.4, 0.06), (x + 0.05, D - 0.1, 0.42), "wood_raw", (0.5, 0.38, 0.27, 0), skip="bt")
        # The stove
        n = 8 if far else 16
        iron = plain("#17161a", "metal")
        m.lathe([(0.2, 0.12), (0.24, 0.2), (0.27, 0.42), (0.23, 0.66), (0.17, 0.78), (0.2, 0.8), (0.19, 0.83), (0.075, 0.88), (0.075, 1.1)], "metal", n, (px, py, 0.06), iron)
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
                log(m, (x0, y, 0.09 + row * 0.168), (x0 + 0.42, y + rng.normal(0, 0.015), 0.09 + row * 0.168), r, far, row * 10 + i)
        ridge(m, [(W + 0.3, y, z) for y, z in ((0.33, 0.83), (0.5, 0.92), (0.75, 0.93), (1.0, 0.93), (1.22, 0.84), (1.45, 0.74))], 0.44, 0.12, far, 9)
        # Drift along the foot, a trodden step.
        ridge(m, line((-W - 0.1, -0.02, -0.02), (door[0] - 0.12, -0.02, -0.02), 6), 0.34, 0.14, far, 10)
        ridge(m, line((door[1] + 0.12, -0.02, -0.02), (W + 0.1, -0.02, -0.02), 6 if far else 12), 0.36, 0.17, far, 11)
        ridge(m, line((-W, 0.1, -0.02), (-W, D, -0.02), 6 if far else 12), 0.42, 0.22, far, 12)
        ridge(m, line((W + 0.1, 1.6, -0.02), (W + 0.05, D, -0.02), 6), 0.4, 0.2, far, 13)
        m.bevel_box((door[0] - 0.05, -0.42, -0.05), (door[1] + 0.05, -0.03, 0.06), 0.02, "planks", (0.4, 0.33, 0.27, 0.4))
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
    white = settled(f, 0.135, round_=0.1, lip=0.014, steep=0.9, bumps=0.09, size=0.4, seed=5, keep=lambda x, z, y: y > 0.38)

    def draw(m: Fine, far: bool) -> None:
        lay(m, f, 260 if far else 1300, "bark_maple", (0.5, 0.45, 0.4), paint, far=far)
        snowed(m, f, 150 if far else 900, white, far)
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
    lay(m, f, 130 if far else 900, "plastic", rgb("#d9d5cb"), [Coat(grown(tongue, 0.001), "plastic", rgb("#b9b3a6"), 0.016, False), dark], far=far, shade=lambda p, n: 0.72 + 0.28 * np.clip(f.at(p + n * 0.012) / 0.012, 0, 1))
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
    white = settled(f, 0.13, round_=0.1, lip=0.014, steep=0.9, bumps=0.09, size=0.4, seed=12, keep=lambda x, z, y: (y > 0.38) * (1 - 0.42 * np.exp(-(((x - 0.33) / 0.17) ** 2 + ((z - 0.02) / 0.16) ** 2) ** 2)))
    ys = np.arange(0.43, 0.6, 0.002)
    level = lambda x, z: float(ys[np.argmax(white.at(np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], -1)) > 0)])

    def draw(m: Fine, far: bool) -> None:
        lay(m, f, 260 if far else 1300, "bark_maple", (0.5, 0.45, 0.4), paint, far=far)
        snowed(m, f, 150 if far else 900, white, far)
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
    both(a, draw)
    a.solid_box(-0.97, -0.2, 0.97, 0.2, 0.45)
    return a


PIVOT = 2.32
"""Height of the swings' bar; the seats' own origin lies on it, at x = -0.72 and 0.72."""


def swings() -> Asset:
    a = Asset("swings")

    def draw(m: Fine, far: bool) -> None:
        n = 5 if far else 10
        green = plain("#3f6a52", "metal")
        m.tube([(-1.72, 0, PIVOT + 0.035), (1.72, 0, PIVOT + 0.035)], 0.032, "metal", n, green)
        for s in (-1, 1):
            for y in (-1, 1):
                m.tube([(s * 1.62, 0.02 * y, PIVOT + 0.03), (s * 1.86, 0.98 * y, -0.12)], 0.027, "metal", n, green)
                # Snow blown on one side of each leg, and at its foot.
                p = line((s * 1.665, 0.2 * y, PIVOT * 0.83), (s * 1.845, 0.92 * y, 0.02), 4 if far else 12)
                p[:, 2] += 0.022
                if y < 0:
                    ridge(m, p, 0.036, 0.024, far, int(s + 3))
            m.tube([(s * 1.765, -0.6, 0.85), (s * 1.765, 0.6, 0.85)], 0.018, "metal", 4 if far else 8, green)
            ridge(m, line((s * 1.765, -0.58, 0.866), (s * 1.765, 0.58, 0.866), 4 if far else 9), 0.045, 0.04, far, 7)
        ridge(m, line((-1.73, 0, PIVOT + 0.055), (1.73, 0, PIVOT + 0.055), 6 if far else 26), 0.085, 0.075, far, 1)
        if not far:
            for s in (-1, 1):
                for d in (-0.23, 0.23):
                    m.lathe([(0.036, -0.02), (0.038, 0), (0.036, 0.02)], "metal", 10, (s * 0.72 + d, 0, PIVOT + 0.035))
                    m.push((s * 0.72 + d, 0, PIVOT + 0.035), roll=90)
                    m.lathe([(0.036, -0.016), (0.039, 0), (0.036, 0.016)], "metal", 10, tint=(0.4, 0.4, 0.4, 0))
                    m.pop()
                    m.tube([(s * 0.72 + d, 0, PIVOT + 0.002), (s * 0.72 + d, 0.012, PIVOT - 0.012), (s * 0.72 + d, 0, PIVOT - 0.024)], 0.005, "metal", 5)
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
            m.tube([(s * 0.235, 0, -drop + 0.005), (s * 0.235, 0, -drop - 0.03)], 0.011, "metal", 4 if far else 6, (0.35, 0.35, 0.35, 0))

        def strap(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x = (u - 0.5) * 0.47
            sag = 0.055 * (1 - (x / 0.235) ** 2)
            return np.stack([x, (v - 0.5) * 0.15, -drop - 0.02 - sag - 0.006 * (2 * v - 1) ** 2], -1)
        nu, nv = (4, 1) if far else (12, 3)
        m.grid(strap, nu, nv, "rubber", (0.6, 0.6, 0.62, 0))
        m.grid(lambda u, v: strap(1 - u, v) - (0, 0, 0.012), nu, nv, "rubber", (0.5, 0.5, 0.5, 0))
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
        # A dusting, thickest between the slats' ends.
        m.snow([(-0.21, 0.05, 0.172), (0.12, 0.02, 0.172), (0.17, 0.52, 0.172), (-0.2, 0.53, 0.172)], 0.05, 0.004, 0.2 if far else 0.09, 0.012, 4)
        if not far:
            m.snow([(-0.09, -0.36, 0.172), (0.13, -0.38, 0.172), (0.11, -0.18, 0.172), (-0.1, -0.2, 0.172)], 0.03, 0.003, 0.1, 0.008, 6)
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
    """A telephone on a pedestal, its hood still lit. The receiver is off the hook and hangs on its cord below the shelf; three coins lie ready, and the directory is open. 1990s, no company's."""
    a = Asset("payphone")

    def draw(m: Fine, far: bool) -> None:
        steel, dark, blue = (0.5, 0.5, 0.52, 0.1), plain("#1c1d20"), plain("#234a78")
        m.bevel_box((-0.32, -0.3, -0.18), (0.32, 0.34, -0.05), 0.02, "concrete")
        m.box((-0.09, 0.08, -0.08), (0.09, 0.2, 1.0), "metal", (0.32, 0.32, 0.34, 0.2), skip="b")
        box = (lambda lo, hi, r, *q: m.box(lo, hi, *q)) if far else m.bevel_box
        # Hood: back, two wings cut away in front, a roof with the tube behind a milky panel.
        box((-0.35, 0.17, 0.98), (0.35, 0.21, 2.02), 0.01, "metal", steel)
        for s in (-1, 1):
            o = [(0.17, 0.98), (-0.02, 1.0), (-0.12, 1.16), (-0.16, 1.5), (-0.2, 1.86), (-0.2, 2.02), (0.17, 2.02)]
            x0, x1 = s * 0.33, s * 0.35
            out, in_ = [(x1, y, z) for y, z in o], [(x0, y, z) for y, z in o]
            m.poly(out[::-1] if s > 0 else out, "plastic", blue)
            m.poly(in_ if s > 0 else in_[::-1], "metal", steel)
            for i in range(len(o)):
                j = (i + 1) % len(o)
                q = [in_[i], in_[j], out[j], out[i]]
                m.poly(q if s < 0 else q[::-1], "metal", (0.42, 0.42, 0.44, 0))
        box((-0.36, -0.215, 2.02), (0.36, 0.215, 2.15), 0.015, "plastic", blue)
        glow = (1.0, 0.6, 0.27)
        m.poly([(-0.32, -0.19, 2.018), (-0.32, 0.15, 2.018), (0.32, 0.15, 2.018), (0.32, -0.19, 2.018)], "lit", (*glow, 0.32))
        # The sign over the opening: a plain lit strip with a receiver's outline.
        m.poly([(-0.31, -0.217, 2.04), (0.31, -0.217, 2.04), (0.31, -0.217, 2.13), (-0.31, -0.217, 2.13)], "lit", (0.9, 0.56, 0.27, 0.12))
        if not far:
            m.tube([(0.1 * np.sin(q), -0.219, 2.055 + 0.05 * np.cos(q)) for q in np.linspace(-1.25, 1.25, 9)], [0.0135, 0.0115, 0.0085, 0.0075, 0.0075, 0.0075, 0.0085, 0.0115, 0.0135], "plastic", 6, dark)
            for s in (-1, 1):
                m.bevel_box((s * 0.095 - 0.021, -0.226, 2.05), (s * 0.095 + 0.021, -0.212, 2.076), 0.005, "plastic", dark)
        # The set
        box((-0.125, 0.03, 1.22), (0.125, 0.175, 1.78), 0.012, "metal", (0.3, 0.3, 0.32, 0.1))
        if not far:
            m.box((-0.11, 0.027, 1.24), (0.11, 0.031, 1.76), "metal", (0.52, 0.52, 0.54, 0.1))
            for r in range(4):
                for k in range(3):
                    m.bevel_box((-0.008 + k * 0.031, 0.017, 1.46 + r * 0.03), (0.016 + k * 0.031, 0.028, 1.482 + r * 0.03), 0.003, "metal", (0.8, 0.8, 0.82, 0))
            m.box((-0.012, 0.0245, 1.62), (0.09, 0.028, 1.70), "paper", plain("#cfc9b8", "paper"))
            m.box((0.05, 0.022, 1.725), (0.058, 0.0272, 1.75), "rubber")
            m.bevel_box((-0.02, 0.014, 1.27), (0.075, 0.028, 1.345), 0.005, "metal", (0.35, 0.35, 0.36, 0))
            m.bevel_box((-0.095, -0.005, 1.69), (-0.045, 0.03, 1.715), 0.004, "chrome")
        # The receiver: nobody put it back.
        m.push((-0.13, -0.165, 0.60), yaw=62, roll=9, pitch=5)
        m.tube([(0, 0.0, 0.0), (0, -0.008, 0.06), (0, -0.008, 0.16), (0, 0.0, 0.22)], 0.0135, "plastic", 5 if far else 8, dark)
        for z in (-0.005, 0.225):
            m.push((0, 0.036, z), pitch=90)
            m.lathe([(0.0, 0.0), (0.027, 0.0), (0.0285, 0.02), (0.022, 0.044), (0.0, 0.05)], "plastic", 6 if far else 12, tint=dark)
            m.pop()
        m.pop()
        coil = clay.smooth([(0.09, 0.03, 1.26), (0.06, -0.02, 1.12), (-0.03, -0.1, 1.075), (-0.1, -0.135, 1.03), (-0.115, -0.15, 0.94), (-0.108, -0.16, 0.845)], 6 if far else 40)
        m.tube(coil, 0.0055 if far else np.where(np.arange(40) % 2, 0.0066, 0.005), "chrome", 4 if far else 6, (0.4, 0.4, 0.42, 0))
        # Shelf with the directory's empty binder.
        box((-0.31, -0.08, 1.03), (0.31, 0.17, 1.06), 0.006, "metal", steel)
        m.push((0.17, 0.045, 1.06), yaw=8)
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
                m.lathe([(0.0125, 0.0), (0.0125, 0.002), (0.0, 0.002)], "metal", 11, (x, y, 1.0605 + z), plain(col, "metal"))
        m.snow([(-0.355, -0.21, 2.15), (0.355, -0.21, 2.15), (0.355, 0.21, 2.15), (-0.355, 0.21, 2.15)], 0.125, 0.02, 0.3 if far else 0.1, 0.01, 3)
        m.snow([(-0.3, -0.13, 1.06), (0.05, -0.13, 1.06), (0.02, -0.02, 1.06), (-0.3, -0.03, 1.06)], 0.022, 0.004, 0.3 if far else 0.1, 0.004, 5)
    both(a, draw)
    a.lamp("porch", (0, -0.02, 1.98), 0.3, (1, 0.58, 0.25), 0.1)
    a.solid_box(-0.36, -0.2, 0.36, 0.24)
    a.sound("hum", (0, 0, 2.0))
    return a


def hydrant() -> Asset:
    a = Asset("hydrant")

    def draw(m: Fine, far: bool) -> None:
        v, f, n = scanned("fire_hydrant", 300 if far else 1900, 0.78, -1)
        mid = v[f].mean(1)
        cap = mid[:, 2] > 0.6
        colour = np.where(cap[:, None], plain("#c9c4b4", "paint")[:3], plain("#a8231c", "paint")[:3])
        worn = 0.85 + 0.15 * np.random.default_rng(1).uniform(-1, 1, len(f))
        tint = np.concatenate([np.repeat((colour * worn[:, None])[:, None], 3, 1), np.full((len(f), 3, 1), 0.4)], -1)
        m.push((0, 0, -0.05))
        m.triangles_of(v, f, ["paint"] * len(f), tint, n)
        top = v[:, 2].max()
        r = np.hypot(*v[(v[:, 2] > top - 0.09) & (v[:, 2] < top - 0.03)][:, :2].T).max()
        heap(m, (0, 0, top - 0.05), max(0.075, min(0.12, r)), 0.12, far, 2)
        m.pop()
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
        n = 9 if far else 24
        foot = [(0.21, -0.06), (0.212, 0.035), (0.198, 0.05), (0.165, 0.056), (0.16, 0.085), (0.125, 0.105)]
        shaft = [(0.104, 0.15), (0.092, 0.3), (0.09, 0.42), (0.104, 0.52)]
        bowl = [(0.128, 0.55), (0.12, 0.575), (0.19, 0.61), (0.262, 0.665), (0.289, 0.70), (0.301, 0.725), (0.299, 0.75), (0.28, 0.762), (0.25, 0.74)]
        many = [*foot, *shaft, *bowl]

        def worn(t: np.ndarray, z: np.ndarray) -> np.ndarray:
            out = 0.0035 * np.sin(3 * t + z * 11) + 0.0025 * np.sin(7 * t - z * 23)
            out -= 0.009 * (0.5 + 0.5 * np.cos(t * 6)) * np.exp(-(((z - 0.34) / 0.17) ** 4))
            for at, h, wide, deep in ((-1.15, 0.745, 0.12, 0.03), (-2.4, 0.73, 0.2, 0.017), (0.9, 0.75, 0.15, 0.024), (-0.7, 0.045, 0.16, 0.022), (2.2, 0.05, 0.3, 0.015)):
                d = (t - at + np.pi) % (2 * np.pi) - np.pi
                out -= deep * np.exp(-((d / wide) ** 4) - ((z - h) / 0.03) ** 4)
            return out

        def stone(t: np.ndarray, z: np.ndarray, r: np.ndarray) -> np.ndarray:
            # Pale where rain washes it, black with moss under the bowl, in the flutes and near the ground; fresh stone in the breaks.
            wet = np.exp(-(((z - 0.6) / 0.05) ** 2)) + 0.6 * np.exp(-(((z - 0.1) / 0.06) ** 2)) + 0.5 * (0.5 + 0.5 * np.cos(t * 6)) * (abs(z - 0.34) < 0.17)
            run = np.clip(np.sin(t * 5 + 1) * np.sin(t * 11), 0, 1) * (z > 0.6)
            k = 0.62 * (1 - 0.55 * np.clip(wet, 0, 1)) * (1 - 0.35 * run)
            fresh = np.clip((-worn(t, z) - 0.012) / 0.012, 0, 1) * (abs(z - 0.34) > 0.2)
            k = k * (1 - fresh) + 0.85 * fresh
            return np.stack([k, k * 0.985, k * (0.9 - 0.08 * np.clip(wet, 0, 1))], -1)
        turned(m, [many[i] for i in (0, 1, 4, 6, 9, 11, 13, 15, 17)] if far else many, "concrete", n, stone, worn)
        rng = np.random.default_rng(4)

        def bun(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            t, q = u * 2 * np.pi, 1 - v
            r = q**0.8 * (0.292 + 0.01 * np.sin(2 * t + 1) + 0.008 * np.sin(5 * t))
            # Blown a little to one side; over the rim it bulges.
            z = 0.735 + 0.142 * np.clip(1 - q**3.4, 0, 1) ** 0.55 * (1 + 0.09 * np.cos(t - 0.8) * q)
            for x, y in ((-0.05, -0.1), (-0.015, -0.055), (0.035, -0.02), (0.07, 0.04)):
                z = z - 0.018 * np.exp(-(((r * np.cos(t) - x) / 0.016) ** 2 + ((r * np.sin(t) - y) / 0.02) ** 2))
            return np.stack([r * np.cos(t), r * np.sin(t), z], -1)
        m.grid(bun, 9 if far else 24, 4 if far else 10, "snow")
        for _ in range(3 if far else 6):
            t = rng.uniform(0, 6.28)
            icicle(m, (0.288 * np.cos(t), 0.288 * np.sin(t), 0.708), rng.uniform(0.02, 0.09), 0.006, 3 if far else 5)
    both(a, draw)
    a.solid_circle((0, 0), 0.26, 0.85)
    return a


ASSETS = [hut, bench_skates, bench_log, swings, swing_seat, swing_seat_snow, sled_wood, sled_plastic, train, train_engine, train_car, payphone, hydrant, birdbath]
