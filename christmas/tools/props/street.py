"""Street and yard: the sodium lamp, mailboxes, a basketball hoop, a ladder left at the gutter with the box of lights below it, papers nobody took in."""

from __future__ import annotations

from shape import (
    Asset,
    Coat,
    Fine,
    Sculpt,
    both,
    clay,
    every,
    lay,
    np,
    plain,
    settled,
    snowed,
)
from things import drift, heap, icicle, line, log, ridge, turned, wire

SODIUM = (1.0, 0.26, 0.0)
ORDER = ("red", "blue", "green", "orange", "amber")
GREEN_WIRE = "#16301c"


def streetlamp() -> Asset:
    """A cobra head on a wooden pole, fed from below by a pipe up its side: the wires here are buried, so none hang in the air. The arm reaches out over the road, toward -y."""
    a = Asset("streetlamp")
    c = Sculpt((-0.2, -0.16, -0.4), (0.2, 0.2, 0.42), 0.009)
    c.blob((0, 0.01, 0.04), (0.15, 0.085, 0.29), k=0.03)
    c.limb([(0, 0.02, -0.2, 0.06), (0, 0.025, -0.36, 0.045)], 0.06)
    c.block((0, -0.13, 0), (0.3, 0.09, 0.5), round_=0.01, k=0.02, mode="carve")
    lens = c.blob((0, -0.035, 0.09), (0.115, 0.075, 0.165), k=0.004)
    f = c.field()

    paint = [Coat(every(lambda p: lens(p) - 0.004, lambda p: p[:, 1] + 0.034), "lit", (1.0, 0.27, 0.01), 0.03)]
    white = settled(f, 0.055, round_=0.05, lip=0.004, steep=1.1, seed=4)
    reach, high = 1.95, 8.24

    def draw(m: Fine, far: bool) -> None:
        n = 7 if far else 16
        rng = np.random.default_rng(3)
        z = np.array([-0.3, 9.35]) if far else np.linspace(-0.3, 9.35, 9)
        m.tube([(0.012 * np.sin(h), 0.012 * np.cos(h * 0.7), h) for h in z], np.interp(z, (0, 9.35), (0.135, 0.095)), "wood_raw", n, (0.4, 0.36, 0.32, 0.4))
        heap(m, (0, 0, 9.34), 0.105, 0.11, far, 1)
        # The arm: a tube swept up and out from two clamps.
        arm = clay.smooth([(0, -0.1, 7.5), (0, -0.5, 7.86), (0, -1.05, 8.12), (0, -reach + 0.3, high + 0.02)], 6 if far else 16)
        m.tube(arm, 0.031, "metal", 5 if far else 9, (0.42, 0.42, 0.43, 0.2), caps=False)
        m.tube([(0, -0.1, 7.05), (0, -0.52, 7.86)], 0.014, "metal", 4 if far else 6, (0.4, 0.4, 0.41, 0.2), caps=False)
        top = arm[2 if far else 5 :].copy()
        top[:, 2] += 0.026
        ridge(m, top, 0.055, 0.045, far, 2)
        m.push((0, -reach - 0.02, high), pitch=4)
        lay(m, f, 130 if far else 900, "metal", (0.42, 0.42, 0.42), paint, glow=lambda p, q: 3.0 - 7 * np.clip(np.hypot(p[:, 0], p[:, 2] - 0.09) - 0.05, 0, 0.25), far=far)
        snowed(m, f, 60 if far else 340, white, far)
        m.pop()
        # Pipe, straps, a band with a number no one can read, a transformer's place left empty.
        m.tube([(0.128, 0.05, -0.1), (0.118, 0.045, 4.0), (0.112, 0.04, 7.3)], 0.025, "metal", 4 if far else 8, (0.36, 0.36, 0.37, 0.4), caps=False)
        if not far:
            wire(m, [(0.112, 0.04, 7.28), (0.115, 0.03, 7.42), (0.09, -0.06, 7.5), (0.03, -0.14, 7.42), (0.01, -0.13, 7.53)], 0.009, far, "#141416")
            for h in (0.7, 2.2, 3.7, 5.2, 6.7):
                r = np.interp(h, (0, 9.35), (0.137, 0.097))
                m.lathe([(r + 0.001, h), (r + 0.004, h + 0.002), (r + 0.004, h + 0.03), (r + 0.001, h + 0.032)], "metal", 16, tint=(0.35, 0.35, 0.36, 0.3))
            for h in (7.02, 7.5):
                m.bevel_box((-0.05, -0.135, h - 0.07), (0.05, -0.08, h + 0.07), 0.008, "metal", (0.35, 0.35, 0.36, 0.3))
            m.box((-0.035, -0.139, 1.72), (0.035, -0.13, 1.84), "metal", (0.55, 0.55, 0.5, 0.3))
            for _ in range(9):  # Staples of lost-cat notices, a corner of one left.
                t, h = rng.uniform(-2.4, -0.8), rng.uniform(1.25, 1.65)
                m.box((0.132 * np.cos(t) - 0.006, 0.132 * np.sin(t) - 0.003, h), (0.132 * np.cos(t) + 0.006, 0.132 * np.sin(t) + 0.003, h + 0.002), "metal")
        # Snow blown up one side.
        t = np.radians(150)

        def stripe(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            h = 0.05 + v * 6.4
            wide = (0.42 + 0.16 * np.sin(h * 1.9) + 0.1 * np.sin(h * 5.3)) * np.sqrt(np.clip(1 - v, 0, 1)) * np.clip(np.sin(h * 2.6 + 1) + 1.5, 0.12, 1)
            g = t + (u - 0.5) * 2 * wide
            r = np.interp(h, (0, 9.35), (0.135, 0.095)) + 0.02 * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) - 0.004
            return np.stack([0.012 * np.sin(h) + r * np.cos(g), 0.012 * np.cos(h * 0.7) + r * np.sin(g), h], -1)
        m.grid(stripe, 2 if far else 5, 6 if far else 34, "snow")
    both(a, draw)
    a.lamp("sodium", (0, -reach - 0.11, high - 0.08), 11.5, SODIUM, 0.09)
    a.solid_circle((0, 0), 0.17)
    a.sound("hum", (0, -reach, high))
    return a


def box_body(m: Fine, far: bool, tint: tuple[float, ...], long: float = 0.49, wide: float = 0.17, tall: float = 0.225) -> None:
    """The arched tin box, its floor on z = 0, door toward -y, a flag on its right side."""
    n = 4 if far else 11
    r = wide / 2
    prof = [(-r, 0.0), (r, 0.0), *[(r * np.cos(t), tall - r + r * np.sin(t)) for t in np.linspace(0, np.pi, n)]]
    k = len(prof)

    def ring(y: float, s: float = 1.0) -> np.ndarray:
        return np.array([(x * s, y, tall / 2 + (z - tall / 2) * s) for x, z in prof])
    y0, y1 = -long / 2, long / 2
    v = np.vstack([ring(y0), ring(y1)])
    m.add(v, [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], "metal", tint, smooth=True)
    m.add(ring(y1), [range(k)[::-1]], "metal", tint)
    if far:
        m.add(ring(y0), [range(k)], "metal", tint)
        return
    # Door: a pressed panel with a rolled rim, a latch above and a pull.
    a, b, c = ring(y0 - 0.012, 1.035), ring(y0 + 0.02, 1.035), ring(y0 - 0.006, 0.86)
    m.add(np.vstack([a, b]), [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], "metal", tint, smooth=True)
    m.add(np.vstack([a, c]), [((i + 1) % k, k + (i + 1) % k, k + i, i) for i in range(k)], "metal", tint)
    m.add(c, [range(k)], "metal", tint)
    m.bevel_box((-0.013, y0 - 0.034, tall - 0.03), (0.013, y0 - 0.008, tall + 0.012), 0.004, "metal", (0.4, 0.4, 0.4, 0.2))
    m.bevel_box((-0.022, y0 - 0.026, 0.075), (0.022, y0 - 0.006, 0.09), 0.004, "metal", (0.4, 0.4, 0.4, 0.2))
    for y in (y0 + 0.16, y1 - 0.1):
        rib = np.vstack([ring(y, 1.012), ring(y + 0.012, 1.012)])
        m.add(rib, [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], "metal", tint, smooth=True)


def flag(m: Fine, x: float, up: bool = True) -> None:
    red = plain("#b01c18", "paint")
    m.push((x, 0.0, 0.13), pitch=0 if up else 88)
    m.box((0, -0.011, -0.03), (0.004, 0.011, 0.25), "paint", red)
    m.box((0, -0.011, 0.19), (0.004, 0.075, 0.25), "paint", red)
    m.pop()


def mailbox() -> Asset:
    """Dented tin on a cedar post with a brace; the flag is up: somebody's cards never went out."""
    a = Asset("mailbox")

    def draw(m: Fine, far: bool) -> None:
        tin = (0.72, 0.72, 0.7, 0.3)
        wood = (0.5, 0.45, 0.4, 0.4)
        m.push(yaw=0, roll=1.8, pitch=-1)
        post = m.box if far else (lambda lo, hi, *q: m.bevel_box(lo, hi, 0.008, *q))
        post((-0.05, -0.02, -0.12), (0.05, 0.08, 1.06), "wood_raw", wood)
        post((-0.045, -0.25, 1.0), (0.045, 0.2, 1.045), "wood_raw", wood)
        if not far:
            m.push((0, -0.015, 0.7), pitch=33)
            m.bevel_box((-0.032, -0.028, 0.0), (0.032, 0.03, 0.36), 0.006, "wood_raw", wood)
            m.pop()
        m.push((0, 0, 1.05), yaw=-2)
        box_body(m, far, tin)
        if not far:
            flag(m, 0.092)
        # A loaf of snow, thickest behind the ridge's middle, lapping over the door; down each side it thins out where it slid.
        def loaf(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            ease = lambda x: x + 0.13 * np.sin(2 * np.pi * x) * -1
            u, v = ease(u), ease(v)
            t, y = np.pi * (0.17 + 0.66 * u) + 0.05 * np.sin(v * 9), -0.262 + 0.51 * v + 0.012 * np.sin(u * 8)
            e = np.minimum(np.minimum(v, 1 - v) * 0.51, np.minimum(u, 1 - u) * 0.19) / 0.062
            k = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1))
            r = 0.087 + (0.022 + 0.078 * np.sin(t) ** 3) * k * (1 + 0.13 * np.sin(y * 13 + 1) + 0.06 * np.sin(y * 31))
            return np.stack([r * np.cos(t), y, 0.14 + r * np.sin(t) - 0.004 * (e < 1e-6)], -1)
        m.grid(lambda u, v: loaf(1 - u, v), 4 if far else 11, 3 if far else 12, "snow")
        m.pop()
        drift(m, (0.05, 0.06), 0.26, 0.12, far, 9, at=(0, 0.03, 0))
        # A red bow, tied on for the season.
        if not far:
            red = plain("#a01c1e", "cloth_plain")
            m.lathe([(0.079, 0.86), (0.083, 0.875), (0.079, 0.89)], "cloth_plain", 4, (0, 0.03, 0), red)
            for s in (-1, 1):
                m.tube([(0, -0.035, 0.875), (s * 0.05, -0.05, 0.91), (s * 0.09, -0.045, 0.89), (s * 0.06, -0.048, 0.86), (0, -0.035, 0.875)], [0.006, 0.013, 0.012, 0.012, 0.006], "cloth_plain", 6, red)
                m.tube([(0, -0.04, 0.87), (s * 0.03, -0.045, 0.81), (s * 0.05, -0.04, 0.75)], [0.006, 0.012, 0.01], "cloth_plain", 5, red)
        m.pop()
    both(a, draw)
    a.solid_circle((0, 0), 0.14, 1.2)
    return a


def mailbox_brick() -> Asset:
    a = Asset("mailbox_brick")

    def draw(m: Fine, far: bool) -> None:
        m.box((-0.3, -0.3, -0.12), (0.3, 0.3, 1.24), "brick", (0.5, 0.5, 0.5, 0.2), skip="b")
        cast = (0.55, 0.53, 0.5, 0.3)
        if far:
            m.box((-0.345, -0.345, 1.24), (0.345, 0.345, 1.32), "concrete", cast)
        else:
            m.bevel_box((-0.345, -0.345, 1.24), (0.345, 0.345, 1.32), 0.015, "concrete", cast)
        # The box let into it, only its door and a frame to be seen.
        m.push((0, -0.105, 0.86))
        box_body(m, far, plain("#26282b", "metal"), 0.46, 0.18, 0.24)
        m.pop()
        if not far:
            m.push((0.13, -0.315, 0.82))
            flag(m, 0.05, False)
            m.pop()
            # A slot for the paper and a cast number plate, blank with frost.
            m.box((-0.12, -0.304, 0.52), (0.12, -0.299, 0.68), "rubber", (0.3, 0.3, 0.3, 0))
            for lo, hi in (((-0.135, 0.505), (0.135, 0.52)), ((-0.135, 0.68), (0.135, 0.695)), ((-0.135, 0.52), (-0.12, 0.68)), ((0.12, 0.52), (0.135, 0.68))):
                m.box((lo[0], -0.312, lo[1]), (hi[0], -0.3, hi[1]), "concrete", cast)
            ridge(m, line((-0.11, -0.302, 0.522), (0.11, -0.302, 0.522), 7), 0.03, 0.022, far, 4)
        m.snow([(-0.335, -0.335, 1.32), (0.335, -0.335, 1.32), (0.335, 0.335, 1.32), (-0.335, 0.335, 1.32)], 0.125, 0.022, 0.4 if far else 0.085, 0.03, 6)
        drift(m, 0.3, 0.34, 0.13, far, 20, 0.35)
    both(a, draw)
    a.solid_box(-0.32, -0.32, 0.32, 0.32, 1.4)
    return a


def hoop() -> Asset:
    """Beside the drive, facing the street; the net has frozen stiff."""
    a = Asset("hoop")

    def draw(m: Fine, far: bool) -> None:
        n = 5 if far else 11
        black = plain("#23262a", "metal")
        m.tube([(0, 0, -0.1), (0, 0, 2.75), (0, -0.12, 3.15), (0, -0.45, 3.5)] if not far else [(0, 0, -0.1), (0, 0, 2.8), (0, -0.45, 3.5)], 0.045, "metal", n, black)
        m.tube([(0, 0, 2.3), (0, -0.55, 2.98)], 0.02, "metal", 4 if far else 7, black)
        # Backboard: squared below, rounded shoulders.
        y = -0.62
        o = [(-0.56, 2.93), (0.56, 2.93), (0.56, 3.4), *([(0.5, 3.58), (0.36, 3.69)] if not far else [(0.36, 3.69)]), *([(-0.36, 3.69), (-0.5, 3.58)] if not far else [(-0.36, 3.69)]), (-0.56, 3.4)]
        white = plain("#cfccc4", "paint")
        for yy, s in ((y - 0.02, 1), (y + 0.02, -1)):
            m.poly([(x, yy, z) for x, z in o][::s], "paint", white)
        for i in range(len(o)):
            p, q = o[i], o[(i + 1) % len(o)]
            m.poly([(p[0], y - 0.02, p[1]), (p[0], y + 0.02, p[1]), (q[0], y + 0.02, q[1]), (q[0], y - 0.02, q[1])], "paint", white)
        if not far:
            red = plain("#b3281c", "paint")
            for x0, x1, z0, z1 in ((-0.29, 0.29, 3.07, 3.11), (-0.29, 0.29, 3.44, 3.48), (-0.29, -0.25, 3.11, 3.44), (0.25, 0.29, 3.11, 3.44), (-0.55, 0.55, 2.935, 2.96)):
                m.box((x0, y - 0.0215, z0), (x1, y - 0.02, z1), "paint", red, skip="k")
            for s in (-1, 1):
                m.tube([(s * 0.05, 0.02, 3.02), (s * 0.3, y + 0.03, 3.3)], 0.013, "metal", 6, black)
        # Rim, a bracket, the net.
        cy, r, orange = y - 0.04 - 0.23, 0.228, plain("#b8461a", "metal")
        t = np.linspace(0, 2 * np.pi, 13 if far else 33)
        m.tube([(r * np.cos(u), cy + r * np.sin(u), 3.05) for u in t], 0.009 if not far else 0.012, "metal", 4 if far else 7, orange, caps=False)
        m.box((-0.07, y - 0.045, 3.0), (0.07, y - 0.02, 3.09), "metal", orange)
        k = 12
        rings = [(3.04, 0.222), (2.93, 0.19), (2.82, 0.158), (2.71, 0.14), (2.62, 0.138)]
        pale = (0.95, 0.96, 1.0, 0)
        if far:
            v = np.array([(q * np.cos(u), cy + q * np.sin(u), z) for z, q in (rings[0], rings[2], rings[4]) for u in np.arange(6) / 6 * 2 * np.pi])
            m.tube([(0, cy - rings[0][1], 3.04), (0, cy - rings[4][1], 2.62)], 0.004, "cloth_plain", 3, pale, caps=False)
            m.tube([(0.2, cy, 3.04), (0.13, cy, 2.62)], 0.004, "cloth_plain", 3, pale, caps=False)
            m.tube([(-0.2, cy, 3.04), (-0.13, cy, 2.62)], 0.004, "cloth_plain", 3, pale, caps=False)
            del v
        else:
            rng = np.random.default_rng(3)
            node = {(i, j): np.array([(q + rng.normal(0, 0.006)) * np.cos((j + 0.5 * (i % 2)) / k * 2 * np.pi) + 0.012 * i, cy + (q + rng.normal(0, 0.006)) * np.sin((j + 0.5 * (i % 2)) / k * 2 * np.pi) + 0.008 * i, z + rng.normal(0, 0.007)])
                    for i, (z, q) in enumerate(rings) for j in range(k)}
            for i in range(4):
                for j in range(k):
                    for d in (0, 1 if i % 2 else -1):
                        m.tube([node[i, j], node[i + 1, (j + d) % k]], 0.0036, "cloth_plain", 3, pale, caps=False)
            for j in range(k):
                q = node[4, j]
                icicle(m, (q[0], q[1], q[2] + 0.004), rng.uniform(0.012, 0.09), 0.0055, 4)
            ridge(m, [(r * np.cos(u), cy + r * np.sin(u), 3.056) for u in t[:-1]], 0.028, 0.024, far, 5, taper=False)
        ridge(m, [(x, y, z) for x, z in ((-0.52, 3.5), (-0.44, 3.625), (-0.34, 3.69), (0, 3.69), (0.34, 3.69), (0.44, 3.625), (0.52, 3.5))] if far else
              [(x, y, 3.69 - 0.19 * np.clip((abs(x) - 0.34) / 0.19, 0, 1) ** 1.6) for x in np.linspace(-0.53, 0.53, 22)], 0.07, 0.085, far, 6)
        # The ball, where it stopped in October.
        if not far:
            t = np.linspace(-np.pi / 2, np.pi / 2, 9)
            m.lathe([(0.12 * np.cos(u), 0.12 * np.sin(u)) for u in t], "rubber", 14, (0.42, -0.5, 0.045), plain("#9a4a1e", "rubber"))
            heap(m, (0.42, -0.5, 0.1), 0.108, 0.1, far, 8)
    both(a, draw)
    a.solid_circle((0, 0), 0.09)
    return a


def ladder_leaning() -> Asset:
    """Wooden, against the gutter 2.8 m up: its top at y = 0. A string half hung trails from the top rung, still lit."""
    a = Asset("ladder_leaning")
    out, long = 0.86, 3.35
    lean = np.degrees(np.arctan2(out, 2.8))
    strung: list[tuple[np.ndarray, np.ndarray, int]] = []

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(5)
        wood = (0.72, 0.6, 0.42, 0.3)
        m.push((0, -out, 0), pitch=-lean)
        w = lambda h: 0.235 - 0.035 * h / long
        for s in (-1, 1):
            for z0, z1 in ((-0.12, long),):
                p = np.array([(s * w(z) + dx, dy, z) for z in (z0, z1) for dx, dy in ((-0.016, -0.036), (0.016, -0.036), (0.016, 0.036), (-0.016, 0.036))])
                m.add(p, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], "wood_raw", wood)
        for i in range(11):
            z = 0.2 + i * 0.3
            m.tube([(-w(z), 0, z), (w(z), 0, z)], 0.0165, "wood_raw", 4 if far else 8, wood, caps=False)
            # Bare where boots went up; the rest has its line of snow.
            if i not in (1, 3, 4):
                m.pop()
                o = np.array([0, -out + np.sin(np.radians(lean)) * z, np.cos(np.radians(lean)) * z + 0.013])
                ridge(m, line(o - (w(z) - 0.02, 0, 0), o + (w(z) - 0.02, 0, 0), 4 if far else 9), 0.042, rng.uniform(0.022, 0.036), far, i)
                m.push((0, -out, 0), pitch=-lean)
        m.pop()
        # The string: over the top rung, down one side, to the ground.
        top = 0.2 + 9 * 0.3
        ty, tz = -out + np.sin(np.radians(lean)) * top, np.cos(np.radians(lean)) * top
        pts = [(-0.17, ty + 0.06, tz - 0.35), (-0.15, ty + 0.035, tz - 0.05), (-0.14, ty, tz + 0.03), (-0.12, ty - 0.045, tz - 0.08), (-0.06, ty - 0.1, tz - 0.7), (0.06, ty - 0.16, tz - 1.35), (-0.03, ty - 0.27, tz - 1.95), (0.1, ty - 0.42, 0.24), (0.3, -out - 0.28, 0.03), (0.62, -out - 0.2, 0.02), (0.85, -out - 0.42, 0.015)]
        p = wire(m, pts, 0.0032, far, GREEN_WIRE, 30 if far else 90)
        if not far:
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            for i, s in enumerate(np.arange(0.1, run[-1] - 0.05, 0.305)):
                q = np.array([np.interp(s, run, p[:, k]) for k in range(3)])
                d = np.array([rng.normal(0, 0.5), rng.normal(-0.35, 0.35), -1.0 if q[2] > 0.1 else 0.25])
                strung.append((q, d / np.linalg.norm(d), i))
        # Left on a rung: a hammer? No, a mitten.
        if not far:
            m.push((0.1, -out + np.sin(np.radians(lean)) * 1.4 - 0.03, np.cos(np.radians(lean)) * 1.4 - 0.09), yaw=20, roll=8)
            red = plain("#8c2430", "wool")
            m.lathe([(0.0, 0.0), (0.03, 0.01), (0.044, 0.05), (0.042, 0.1), (0.034, 0.13), (0.038, 0.18), (0.0, 0.18)], "wool", 10, tint=red)
            m.pop()
    both(a, draw)
    sockets(a, strung, 0)
    a.solid_poly([(-0.27, -out - 0.06), (0.27, -out - 0.06), (0.24, 0.02), (-0.24, 0.02)])
    return a


def sockets(a: Asset, many: list[tuple[np.ndarray, np.ndarray, int]], string: int, dead: tuple[int, ...] = ()) -> None:
    """Green sockets on the near mesh and a C9 in each."""
    for q, d, i in many:
        a.near.tube([q - d * 0.004, q + d * 0.034], [0.0105, 0.0125], "plastic", 6, plain("#173a22"))
        color = ORDER[i % 5] if i % 7 != 5 else "white"
        a.bulb("c9", color, tuple(q + d * 0.032), tuple(d), string, dead=i in dead, clear=color == "white")


def lightbox() -> Asset:
    """A cardboard box of last year's lights, tipped open in the snow, plugged in to see which still work."""
    a = Asset("lightbox")
    many: list[tuple[np.ndarray, np.ndarray, int]] = []
    rng = np.random.default_rng(12)
    # A tangle: a loop wandering in and over the box, then out on the snow.
    pts = []
    for i in range(46):
        t = i * 2.4 + rng.normal(0, 0.5)
        r = rng.uniform(0.04, 0.185)
        pts.append((r * np.cos(t) * 1.15, r * np.sin(t) * 0.85, 0.15 + 0.17 * i / 46 + rng.uniform(-0.04, 0.05)))
    pts += [(0.16, -0.12, 0.38), (0.25, -0.17, 0.37), (0.31, -0.23, 0.17), (0.4, -0.31, 0.03), (0.56, -0.3, 0.015), (0.66, -0.42, 0.018), (0.55, -0.56, 0.02), (0.38, -0.5, 0.025), (0.42, -0.36, 0.03), (0.6, -0.52, 0.016), (0.82, -0.6, 0.012), (1.0, -0.45, 0.012), (1.2, -0.5, 0.01)]
    path = clay.smooth(pts, 300)

    def draw(m: Fine, far: bool) -> None:
        card, dark = (0.62, 0.42, 0.24, 0.3), (0.42, 0.28, 0.16, 0.3)
        w, d, h = 0.26, 0.2, 0.31
        m.push((0, 0, -0.03), yaw=0, roll=2)
        for p0, p1 in (((-w, -d), (w, -d)), ((w, -d), (w, d)), ((w, d), (-w, d)), ((-w, d), (-w, -d))):
            q = [(*p0, 0), (*p1, 0), (*p1, h), (*p0, h)]
            m.poly(q, "paper", card)
            m.poly([(x * 0.98, y * 0.98, z) for x, y, z in q][::-1], "paper", dark)
        m.poly([(-w, -d, 0.06), (w, -d, 0.06), (w, d, 0.06), (-w, d, 0.06)], "paper", dark)
        # Flaps, soft with wet.
        for p0, p1, o, drop in (((-w, -d), (w, -d), (0, -1), 0.6), ((w, -d), (w, d), (1, 0), 0.25), ((w, d), (-w, d), (0, 1), -0.75), ((-w, d), (-w, -d), (-1, 0), 0.8)):
            e = [np.array((*p1, h)), np.array((*p0, h))]
            t = np.array([o[0], o[1], -drop]) / np.hypot(1, drop) * 0.19
            q = [e[1], e[0], e[0] + t, e[1] + t]
            m.poly([tuple(x) for x in q[::-1]], "paper", card)
            m.poly([tuple(x - np.array([0, 0, 0.003])) for x in q], "paper", dark)
        m.pop()
        p = path[:: 5 if far else 1]
        m.tube(p, 0.0034 if not far else 0.005, "rubber", 3 if far else 4, plain(GREEN_WIRE, "rubber"), caps=False)
        if not far:
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            for i, s in enumerate(np.linspace(0.8, run[-1] - 0.1, 34)):
                q = np.array([np.interp(s, run, path[:, k]) for k in range(3)])
                v = rng.normal(0, 1, 3) + (0, 0, 0.5 if q[2] > 0.1 else 0.7)
                v /= np.linalg.norm(v)
                if np.hypot(q[0], q[1]) < 0.3 and q[2] < 0.2:
                    continue
                many.append((q, v, i))
            # Its lid of snow along the rim and a spare carton of bulbs beside it.
            ridge(m, line((-0.25, 0.2, 0.285), (0.25, 0.2, 0.275), 8), 0.03, 0.02, far, 2)
            m.push((-0.42, -0.24, -0.01), yaw=24)
            m.box((-0.09, -0.055, 0), (0.09, 0.055, 0.045), "paper", plain("#8a2420", "paper"), skip="b")
            m.snow([(-0.085, -0.05, 0.045), (0.085, -0.05, 0.045), (0.085, 0.05, 0.045), (-0.085, 0.05, 0.045)], 0.02, 0.003, 0.06, 0.003)
            m.pop()
    both(a, draw)
    sockets(a, many, 1, (4, 17))
    a.solid_box(-0.28, -0.22, 0.28, 0.22, 0.35)
    return a


def newspapers() -> Asset:
    """Five days of them in their bags, the oldest only a swelling in the snow."""
    a = Asset("newspapers")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(8)
        for i, (x, y, yaw, sunk) in enumerate(((0.02, -0.1, 15, 0.012), (-0.33, 0.12, -40, -0.004), (0.36, 0.2, 70, -0.02), (0.12, 0.42, -12, -0.036), (-0.2, -0.42, 48, -0.05))):
            m.push((x, y, 0.033 + sunk), yaw=yaw, pitch=rng.uniform(-3, 6))
            n = 6 if far else 12
            m.push(pitch=90)
            grey = plain("#b4b0a4", "paper")
            m.lathe([(0.0, -0.165), (0.042, -0.165), (0.042, -0.1)] if far else [(0.0, -0.165), (0.037, -0.165), (0.043, -0.15), (0.043, 0.15), (0.037, 0.165), (0.0, 0.165)], "paper", n, tint=grey)
            # The bag, blue or clear, twisted shut at one end.
            bag = plain("#4a6a96" if i % 2 else "#c9c39a")
            m.lathe([(0.0445, -0.1), (0.045, 0.155), (0.009, 0.205), (0.026, 0.25)] if far else [(0.0445, -0.1), (0.046, 0.0), (0.045, 0.155), (0.03, 0.185), (0.009, 0.205), (0.013, 0.225), (0.026, 0.25)], "plastic", n, tint=bag)
            m.pop()
            m.pop()
            m.push((x, y, 0.0), yaw=yaw)
            heap(m, (0.004, 0.02 * (i - 1), 0.012 + sunk), (0.062 + 0.012 * i, 0.105 + 0.03 * i), 0.066 + 0.008 * i, far, i + 3)
            m.pop()
    both(a, draw)
    return a


def cooler() -> Asset:
    """Set out on the step because the refrigerator was full: red, white lid, bottles stuck in the snow beside it."""
    a = Asset("cooler")

    def draw(m: Fine, far: bool) -> None:
        red, white = plain("#a5241f"), plain("#d6d2c8")
        box = (lambda lo, hi, r, *q: m.box(lo, hi, *q)) if far else m.bevel_box
        m.push(yaw=0)
        box((-0.29, -0.17, -0.02), (0.29, 0.17, 0.3), 0.022, "plastic", red)
        m.push((0, 0, 0.3), roll=1.5)
        box((-0.305, -0.185, 0.0), (0.305, 0.185, 0.07), 0.02, "plastic", white)
        m.snow([(-0.295, -0.175, 0.07), (0.295, -0.175, 0.07), (0.295, 0.175, 0.07), (-0.295, 0.175, 0.07)], 0.085, 0.01, 0.4 if far else 0.09, 0.006, 3)
        m.pop()
        if not far:
            m.bevel_box((-0.23, -0.178, 0.05), (0.23, -0.168, 0.24), 0.004, "plastic", plain("#8e1e1a"))
            for s in (-1, 1):
                m.tube([(s * 0.292, -0.08, 0.2), (s * 0.325, -0.075, 0.215), (s * 0.325, 0.075, 0.215), (s * 0.292, 0.08, 0.2)], 0.009, "plastic", 6, white)
            m.bevel_box((-0.03, -0.196, 0.27), (0.03, -0.182, 0.335), 0.004, "plastic", white)
        m.pop()
        for i, (x, y, lean, yaw, col) in enumerate(((0.45, -0.12, 9, 30, "#3a2210"), (0.53, -0.02, -7, 80, "#1d3a22"), (0.43, 0.06, 5, 200, "#3a2210"), (-0.42, -0.1, 14, 120, "#1d3a22"))):
            m.push((x, y, -0.07), yaw=yaw, pitch=lean)
            glass = plain(col, "plastic")
            m.lathe([(0.03, 0.0), (0.031, 0.13), (0.026, 0.16), (0.0135, 0.19), (0.0125, 0.225), (0.0145, 0.228), (0.0145, 0.238), (0, 0.238)] if not far else [(0.03, 0), (0.028, 0.15), (0.012, 0.19), (0, 0.238)], "plastic", 5 if far else 11, tint=glass)
            if not far:
                m.lathe([(0.0315, 0.06), (0.0318, 0.12)], "paper", 11, tint=plain("#cfc7ae", "paper"))
            m.pop()
        for x0, y0, x1, y1, s in ((-0.32, -0.17, 0.32, -0.19, 1), (-0.3, 0.18, 0.3, 0.2, 2)):
            ridge(m, line((x0, y0, -0.02), (x1, y1, -0.02), 4 if far else 9), 0.17, 0.08, far, s)
    both(a, draw)
    a.solid_box(-0.31, -0.19, 0.31, 0.19, 0.4)
    return a


def trashcan() -> Asset:
    """Ribbed zinc, kicked in twice, rust along the bottom; the lid sits askew under a load of snow that has begun to slide, its handle just showing."""
    a = Asset("trashcan")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(6)
        n = 9 if far else 44
        spangle = rng.uniform(0.86, 1.12, n + 1)
        spangle[-1] = spangle[0]

        def dent(t: np.ndarray, z: np.ndarray) -> np.ndarray:
            out = np.zeros(len(t))
            for at, h, wide, tall, deep in ((-1.35, 0.33, 0.42, 0.17, 0.032), (0.5, 0.2, 0.3, 0.15, 0.024), (2.6, 0.45, 0.35, 0.16, 0.026), (-0.3, 0.62, 0.22, 0.05, 0.012)):
                d = (t - at + np.pi) % (2 * np.pi) - np.pi
                out -= deep * np.exp(-((d / wide) ** 2) - ((z - h) / tall) ** 2)
            return out

        def zinc(t: np.ndarray, z: np.ndarray, r: np.ndarray) -> np.ndarray:
            i = np.round(t / (2 * np.pi) * n).astype(int)
            k = 0.56 * spangle[i] * (0.72 + 0.28 * np.clip(z / 0.3, 0, 1))
            valley = (i % 2 == 0) & (z > 0.07) & (z < 0.6)  # Dirt sits in the grooves.
            k = np.where(valley, k * 0.5, k * 1.12)
            rust = np.clip((0.13 - z) / 0.1 + 0.35 * np.sin(t * 9) * np.sin(t * 4), 0, 0.8) * (z < 0.2)
            return k[:, None] * (1 - rust[:, None]) * (1, 1.01, 1.03) + np.array((0.3, 0.15, 0.08)) * rust[:, None]
        if far:
            turned(m, [(0.225, -0.04), (0.272, 0.64)], "metal", n, zinc)
        else:
            groove = lambda t, z: dent(t, z) + 0.0065 * np.where(np.round(t / (2 * np.pi) * n) % 2, 1, -1)
            turned(m, [(0.228, -0.04), (0.236, 0.075), (0.228, 0.085)], "metal", 22, zinc, dent)
            turned(m, [(0.232, 0.08), (0.246, 0.34), (0.262, 0.59)], "metal", n, zinc, groove, smooth=False)
            turned(m, [(0.262, 0.585), (0.274, 0.6), (0.272, 0.655)], "metal", 22, zinc, dent)
        m.push((0.014, -0.01, 0.652), roll=5, pitch=-4)
        turned(m, [(0.288, -0.04), (0.0, 0.07)] if far else [(0.286, -0.042), (0.297, -0.034), (0.292, 0.004), (0.24, 0.032)], "metal", 9 if far else 22, lambda t, z, r: zinc(t, z + 0.7, r) * 1.05)
        if not far:
            m.tube([(-0.065, 0, 0.055), (-0.058, 0, 0.155), (0.058, 0, 0.158), (0.065, 0, 0.055)], 0.008, "metal", 5, (0.36, 0.36, 0.37, 0.3), caps=False)

        def load(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            t, q = u * 2 * np.pi, 1 - v
            # Slid a little toward the front, where it hangs over the edge.
            r = q**0.75 * (0.272 + 0.028 * np.cos(t + 1.3) + 0.012 * np.sin(3 * t + 1) + 0.008 * np.sin(7 * t))
            z = 0.018 + 0.125 * np.clip(1 - q**3, 0, 1) ** 0.6 * (1 + 0.16 * np.cos(t + 1.0) * q + 0.07 * np.sin(3 * t) * q) - 0.03 * np.clip(np.cos(t + 1.3), 0, 1) * q**6
            return np.stack([r * np.cos(t), r * np.sin(t), z], -1)
        m.grid(load, 8 if far else 20, 1 if far else 5, "snow")
        m.pop()
        if not far:
            for s in (-1, 1):
                m.box((min(s * 0.255, s * 0.268), -0.075, 0.46), (max(s * 0.255, s * 0.268), 0.075, 0.5), "metal", (0.3, 0.3, 0.31, 0.3), skip="bk")
                m.tube([(s * 0.262, -0.055, 0.485), (s * 0.292, -0.05, 0.405), (s * 0.292, 0.05, 0.405), (s * 0.262, 0.055, 0.485)], 0.0065, "metal", 5, (0.36, 0.36, 0.37, 0.3), caps=False)
        drift(m, 0.225, 0.26, 0.12, far, 5)
    both(a, draw)
    a.solid_circle((0, 0), 0.3, 0.8)
    return a


def firewood() -> Asset:
    """Split logs between two posts, 1.7 m of them: pale faces with a dark rim of bark, halves and quarters lying any way round. The hatchet is still in the block beside it, chips on the snow."""
    a = Asset("firewood")

    def billet(m: Fine, far: bool, x: float, z: float, r: float, kind: int, turn: float, y0: float, y1: float, rng: np.random.Generator) -> None:
        """kind 0 a round one, 2 a half, 4 a quarter."""
        n = 6 if far else 9
        if kind == 0:
            t = np.arange(n) / n * 2 * np.pi
            q, bark = np.stack([np.cos(t), np.sin(t)], -1) * rng.uniform(0.93, 1.04, (n, 1)), np.ones(n, bool)
        else:
            wide = 2 * np.pi / kind
            k = n - 3 if kind == 4 else n - 2
            t = np.linspace(-wide / 2, wide / 2, k)
            arc = np.stack([np.cos(t), np.sin(t)], -1) * (1.55 if kind == 4 else 1.25)
            q = np.vstack([arc, [(0.06, 0.0)]]) if kind == 4 else arc
            q = q - q.mean(0)
            bark = np.arange(len(q)) < k - 1
        c, s = np.cos(turn), np.sin(turn)
        q = q @ np.array([[c, s], [-s, c]]) * r
        k = len(q)
        tip = rng.normal(0, 0.012, 2)
        front = np.stack([q[:, 0] + x, np.full(k, y0), q[:, 1] + z], -1)
        back = np.stack([q[:, 0] + x + tip[0], np.full(k, y1), q[:, 1] + z + tip[1]], -1)
        pale = rng.uniform(0.6, 0.95)
        face = np.array((pale, pale * rng.uniform(0.62, 0.7), pale * rng.uniform(0.32, 0.4)))
        for i in range(k):
            j = (i + 1) % k
            m.add(np.array([front[i], front[j], back[j], back[i]]), [(0, 1, 2, 3)[::-1]], "bark_maple" if bark[i] else "paper", (0.55, 0.5, 0.46, 0) if bark[i] else (*(face * 0.8), 0.2))
        for ring, w in ((front, 1), (back, -1)):
            mid = ring.mean(0) * 0.85 + ring[0] * 0.15
            inner = mid + (ring - mid) * 0.9
            if far:
                m.add(ring, [range(k)[::w]], "paper", (*face, 0.2))
                continue
            shade = np.vstack([np.tile((*(face * 0.42), 0.4), (k, 1)), np.tile((*face, 0.2), (k, 1)), [(*(face * 0.7), 0.3)]])
            faces = [(i, (i + 1) % k, k + (i + 1) % k, k + i)[::w] for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k)[::w] for i in range(k)]
            m.add(np.vstack([ring, inner, [mid + (0, -0.002 * w, 0)]]), faces, "paper", shade)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(21)
        tops = np.zeros(34)  # How high the pile has grown, along x.
        at = np.linspace(-0.84, 0.84, 34)
        for _ in range(120 if not far else 60):
            r = rng.uniform(0.062, 0.088) * (1.35 if far else 1)
            low = np.array([tops[np.abs(at - x) < r * 0.8].max() for x in at])
            ok = np.abs(at) < 0.86 - r
            i = int(np.where(ok, low + rng.uniform(0, 0.012, 34), 9).argmin())
            z = low[i] + r * 0.86
            if z > 0.80:
                break
            kind = int(rng.choice([0, 2, 4, 4]))
            billet(m, far, at[i], z + 0.04, r, kind, rng.uniform(0, 6.28), -0.2 + rng.normal(0, 0.018), 0.2 + rng.normal(0, 0.018), rng)
            tops[np.abs(at - at[i]) < r * 0.8] = z + r * 0.8
        for s in (-1, 1):
            for y in (-0.12, 0.12):
                m.tube([(s * 0.89, y, -0.1), (s * 0.915, y, 1.02)], 0.026, "wood_raw", 4 if far else 7, (0.5, 0.42, 0.34, 0.2))
                heap(m, (s * 0.915, y, 1.01), 0.038, 0.05, far, s + 2)
        for y in (-0.13, 0.13):
            m.box((-0.95, y - 0.035, -0.05), (0.95, y + 0.035, 0.045), "wood_raw", (0.4, 0.34, 0.28, 0.2))
        # The snow follows the pile's own top.
        most = np.array([tops[max(0, i - 2) : i + 3].max() for i in range(34)])
        high = np.maximum(np.convolve(np.pad(most, 3, "edge"), np.ones(7) / 7, "valid"), 0.66)

        def cap(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x, y = -0.75 + 1.5 * u, -0.225 + 0.45 * v
            e = np.minimum(np.minimum(u, 1 - u) * 1.5, np.minimum(v, 1 - v) * 0.45) / 0.11
            k = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1))
            return np.stack([x, y - 0.012 * np.sin(x * 11) * (v < 0.5), np.interp(x, at, high) + 0.045 + (0.12 + 0.02 * np.sin(x * 7 + 1)) * k - 0.02 * (e < 1e-6)], -1)
        m.grid(cap, 8 if far else 24, 3 if far else 8, "snow")
        ridge(m, line((-0.92, -0.2, -0.03), (0.92, -0.2, -0.03), 5 if far else 13), 0.26, 0.12, far, 8)
        # The block, the hatchet, what flew off.
        m.push((0.55, -0.72, 0))
        log(m, (0, 0, -0.1), (0, 0, 0.3), 0.155, far, 5)
        heap(m, (-0.05, 0.05, 0.292), (0.085, 0.075), 0.03, far, 5)
        m.push((0.045, -0.035, 0.27), yaw=35, pitch=-24)
        m.tube([(0, 0.0, 0.085), (0.0, 0.17, 0.115), (0.0, 0.36, 0.10)], [0.012, 0.0135, 0.016], "wood_raw", 4 if far else 7, (0.78, 0.6, 0.4, 0.1))
        head = [(-0.011, -0.03, 0.0), (0.011, -0.03, 0.0), (0.0145, -0.028, 0.125), (-0.0145, -0.028, 0.125), (-0.0015, 0.045, -0.02), (0.0015, 0.045, -0.02), (0.0145, 0.028, 0.125), (-0.0145, 0.028, 0.125)]
        m.add(np.array(head), [(0, 1, 2, 3), (5, 4, 7, 6), (1, 5, 6, 2), (4, 0, 3, 7), (3, 2, 6, 7), (0, 4, 5, 1)], "metal", (0.42, 0.42, 0.44, 0.3))
        m.pop()
        drift(m, 0.15, 0.2, 0.08, far, 4)
        m.pop()
        if not far:
            for _ in range(22):
                x, y, t, s = rng.normal(0.5, 0.32), rng.normal(-0.95, 0.2), rng.uniform(0, 6.28), rng.uniform(0.012, 0.035)
                m.push((x, y, 0.012), yaw=np.degrees(t), roll=rng.uniform(-15, 15))
                m.poly([(-s, -0.006, 0), (s * 0.8, -0.009, 0.002), (s, 0.006, 0.002), (-s * 0.7, 0.01, 0)], "paper", plain("#c0a070", "paper"))
                m.pop()
    both(a, draw)
    a.solid_box(-0.95, -0.24, 0.95, 0.24, 0.95)
    a.solid_circle((0.55, -0.72), 0.17, 0.35)
    return a


def paper_bag() -> Asset:
    """A canvas paper-round bag set down by its owner, strap trailing, a few papers still in it."""
    a = Asset("paper_bag")

    def draw(m: Fine, far: bool) -> None:
        canvas, dark = plain("#b9a57c", "cloth_plain"), plain("#5c5140", "cloth_plain")

        def side(u: np.ndarray, v: np.ndarray, off: float = 0.0) -> np.ndarray:
            t = u * 2 * np.pi
            w, d = 0.235 - 0.02 * v, 0.095 - 0.03 * v
            c, s = np.cos(t), np.sin(t)
            x, y = np.sign(c) * np.abs(c) ** 0.6 * (w - off), np.sign(s) * np.abs(s) ** 0.7 * (d - off)
            sag = 0.022 * np.sin(3 * t + 1) * v * (1 - 0.4 * v) + 0.012 * np.sin(7 * t) * np.sin(v * 5)
            return np.stack([x * (1 + 0.1 * np.sin(v * np.pi)) + 0.03 * v, y + sag + 0.055 * v, 0.34 * v - 0.03 - 0.03 * v * np.cos(2 * t + 0.6)], -1)
        nu, nv = (8, 2) if far else (30, 8)
        m.grid(side, nu, nv, "cloth_plain", canvas)
        m.grid(lambda u, v: side(1 - u, 1 - 0.7 * v, 0.004)[:, :] * 1.0, nu, 1 if far else 3, "cloth_plain", dark)
        rng = np.random.default_rng(6)
        for i, x in enumerate((-0.13, -0.06, 0.02, 0.09, 0.15)):
            m.push((x + 0.02, 0.045 + 0.02 * (i % 2), 0.12), yaw=rng.uniform(-20, 20), pitch=rng.uniform(-8, 4), roll=rng.uniform(-9, 9))
            m.lathe([(0.034, 0.0), (0.035, 0.255), (0.024, 0.258), (0.018, 0.25), (0.0, 0.252)] if not far else [(0.034, 0.05), (0.035, 0.255), (0, 0.25)], "paper", 6 if far else 12, tint=plain("#aeaa9e", "paper"))
            if not far:
                m.lathe([(0.0362, 0.12), (0.0362, 0.135)], "rubber", 12, tint=plain("#a5532a", "rubber"))
            m.pop()
        strap = clay.smooth([(-0.2, 0.05, 0.29), (-0.27, 0.02, 0.24), (-0.31, -0.09, 0.06), (-0.22, -0.25, 0.012), (0.02, -0.31, 0.012), (0.24, -0.24, 0.014), (0.31, -0.06, 0.05), (0.27, 0.04, 0.22), (0.23, 0.06, 0.28)], 9 if far else 40)
        way = np.gradient(strap, axis=0)
        across = np.cross(way, (0, 0, 1.0))
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        v = np.concatenate([strap - across * 0.021, strap + across * 0.021])
        k = len(strap)
        for turn in (1, -1):
            m.add(v, [(i, i + k, i + k + 1, i + 1)[::turn] for i in range(k - 1)], "cloth_plain", canvas, smooth=True)
        heap(m, (0.1, 0.05, 0.3), (0.12, 0.055), 0.05, far, 2)
    both(a, draw)
    return a


def bicycle() -> Asset:
    """A child's red bicycle leaning on its stand, a tarpaulin thrown over the back half and the snow over that. Nose toward +x, seen from its side."""
    a = Asset("bicycle")
    r, back, front, low = 0.235, -0.44, 0.43, 0.205  # 20 inch wheels

    def draw(m: Fine, far: bool) -> None:
        red, black, steel = plain("#b3201c", "metal"), plain("#1d1d20", "rubber"), (0.5, 0.5, 0.52, 0)
        n = 4 if far else 8
        m.push((0, 0, -0.03), pitch=-8)

        def ring(x: float, turn: float, spokes: int) -> None:
            m.push((x, 0, r + 0.02), yaw=turn)
            t = np.linspace(0, 2 * np.pi, 13 if far else 33)
            m.tube([(r * np.cos(u), 0, r * np.sin(u)) for u in t], 0.021, "rubber", n, black, caps=False)
            if not far:
                m.tube([((r - 0.026) * np.cos(u), 0, (r - 0.026) * np.sin(u)) for u in t], 0.009, "chrome", 5, steel, caps=False)
                for i in range(spokes):
                    u = i / spokes * 2 * np.pi
                    s = 1 if i % 2 else -1
                    m.tube([(0.016 * np.cos(u + 1.2 * s), 0.02 * s, 0.016 * np.sin(u + 1.2 * s)), ((r - 0.03) * np.cos(u), 0, (r - 0.03) * np.sin(u))], 0.0014, "chrome", 3, steel, caps=False)
            m.tube([(0, -0.032, 0), (0, 0.032, 0)], 0.017, "chrome", n, steel)
            # Snow packed on the top of the tyre and lying in the rim below.
            top = [(r * np.cos(u), 0, r * np.sin(u) + 0.016) for u in np.linspace(0.75, 2.4, 5 if far else 12)]
            ridge(m, top, 0.042, 0.034, far, int(x * 10) + 9)
            m.pop()
        ring(back, 0, 20)
        ring(front + 0.02, 24, 20)
        bars = [((back, 0, r + 0.02), (-0.06, 0, low), 0.012), ((back, 0, r + 0.02), (-0.17, 0, 0.5), 0.010), ((-0.06, 0, low), (-0.2, 0, 0.58), 0.015), ((-0.06, 0, low), (0.29, 0, 0.5), 0.0165), ((-0.175, 0, 0.5), (0.275, 0, 0.57), 0.015), ((0.29, 0, 0.48), (0.262, 0, 0.62), 0.018)]
        for p, q, w in bars:
            for s in ((-1, 1) if p[0] == back else (0,)):
                m.tube([(p[0], s * 0.045, p[2]), (q[0], s * 0.02, q[2])], w, "metal", n, red, caps=False)
        for s in (-1, 1):
            m.tube(clay.smooth([(0.29, s * 0.02, 0.49), (0.33, s * 0.047, 0.42), (front + 0.02, s * 0.05, r + 0.02)], 3 if far else 8), 0.011, "metal", n, red, caps=False)
        # High handlebars, white grips with what is left of their streamers.
        m.tube([(0.262, 0, 0.6), (0.245, 0, 0.7)], 0.012, "chrome", n, steel)
        for s in (-1, 1):
            p = clay.smooth([(0.245, 0, 0.7), (0.26, s * 0.09, 0.73), (0.265, s * 0.17, 0.86), (0.2, s * 0.24, 0.885), (0.1, s * 0.265, 0.87)], 5 if far else 14)
            m.tube(p, 0.0105, "chrome", n, steel, caps=False)
            m.tube([p[-1] + (0.075, -s * 0.018, 0.012), p[-1] - (0.02, -s * 0.004, 0.003)], 0.0165, "plastic", n, plain("#d9d5ca"))
            if not far:
                for i, c in enumerate(("#c22a2a", "#d8d4c8", "#2c57a4", "#d8d4c8")):
                    o = p[-1] - (0.018, 0, 0.002)
                    m.tube([o, o + (-0.05, s * (0.01 * i - 0.01), -0.035), o + (-0.06 - 0.01 * i, s * (0.018 * i - 0.02), -0.13)], 0.0025, "plastic", 3, plain(c), caps=False)
                ridge(m, p[7:12] + np.array([0, 0, 0.008]), 0.03, 0.022, far, s + 4)
        # Crank, chain guard, pedals, stand.
        m.tube([(-0.06, -0.05, low), (-0.06, 0.05, low)], 0.02, "chrome", n, steel)
        for s in (-1, 1):
            m.tube([(-0.06, s * 0.05, low), (-0.06 + s * 0.1, s * 0.062, low - s * 0.05)], 0.008, "chrome", n, steel)
            x, z = -0.06 + s * 0.1, low - s * 0.05
            m.box((x - 0.04, min(s * 0.07, s * 0.14), z - 0.011), (x + 0.04, max(s * 0.07, s * 0.14), z + 0.011), "rubber", black)
        if not far:
            m.push((0, -0.052, 0))
            m.poly([(back - 0.03, 0, r - 0.02), (-0.03, 0, low - 0.06), (0.02, 0, low), (-0.02, 0, low + 0.062), (back, 0, r + 0.06)], "metal", red)
            m.poly([(back - 0.03, 0.002, r - 0.02), (-0.03, 0.002, low - 0.06), (0.02, 0.002, low), (-0.02, 0.002, low + 0.062), (back, 0.002, r + 0.06)][::-1], "metal", red)
            m.pop()
        m.tube([(-0.12, 0.03, low + 0.02), (-0.17, 0.2, -0.02)], 0.009, "chrome", n, steel)

        # The sheet: over the saddle and the back wheel, hanging to the ground, pulled into folds between what holds it up: saddle, rack and wheel.
        def tarp(u: np.ndarray, v: np.ndarray, lift: float = 0.0) -> np.ndarray:
            x = -0.80 + 0.86 * u + 0.035 * np.sin(v * 7)
            s = (v - 0.5) * 2 * (1 - 0.40 * np.clip(1 - u / 0.3, 0, 1) ** 2 - 0.16 * np.clip((u - 0.8) / 0.2, 0, 1) ** 2)
            crest = np.interp(x, (-0.85, -0.72, -0.60, -0.44, -0.32, -0.25, -0.17, -0.09, 0.0, 0.08), (0.10, 0.30, 0.47, 0.53, 0.515, 0.60, 0.665, 0.655, 0.57, 0.47))
            side, run = np.sign(s), np.abs(s) * 0.86
            # Folds start as creases at the crest and open downward; between them the sheet is drawn in to the wheel.
            q = x * 23 + 1.3 * np.sin(x * 9 + side) + 0.7 * side
            fold = 1 - np.abs(np.sin(q / 2)) ** 0.75 * 2
            w = 0.035 + 0.04 * np.exp(-(((x + 0.17) / 0.09) ** 2))
            down = np.clip(run - w, 0, 1)
            drop = np.clip(crest - down, 0.0, 1)
            floor = np.maximum(down - crest + 0.012, 0)
            t = np.clip(down / np.maximum(crest, 0.05), 0, 1)
            y = side * (np.minimum(run, w) + (0.11 + 0.05 * np.exp(-(((x + 0.08) / 0.12) ** 2))) * t**0.7 + 0.052 * fold * t**1.1 + floor * (0.75 + 0.2 * fold))
            z = np.maximum(drop, 0.0) + 0.012 + 0.028 * np.clip(floor / 0.06, 0, 1) * np.abs(np.sin(q * 0.5 + 0.6)) - 0.012 * (1 - np.abs(np.sin(q / 2))) * (1 - t)
            return np.stack([x, y, z + lift + 0.012], -1)
        nu, nv = (6, 8) if far else (30, 20)
        blue = plain("#4a7ba6", "plastic")
        m.grid(tarp, nu, nv, "plastic", blue)
        m.grid(lambda u, v: tarp(1 - u, v, -0.004), nu, nv, "plastic", blue)

        def white(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            uu, vv = 0.10 + 0.80 * u + 0.02 * np.sin(v * 9), 0.5 + (v - 0.5) * (0.24 + 0.05 * np.sin(u * 8) + 0.04 * np.sin(u * 23))
            p = tarp(uu, vv)
            p[:, 1] += np.sign(v - 0.5) * 0.018 * np.clip(np.abs(v - 0.5) * 4, 0, 1)
            e = np.minimum(np.minimum(u, 1 - u) * 0.74, np.minimum(v, 1 - v) * 0.24) / 0.055
            k = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1))
            p[:, 2] += 0.012 + (0.055 + 0.012 * np.sin(u * 11)) * k - 0.02 * (e < 1e-6)
            return p
        m.grid(white, 6 if far else 18, 4 if far else 9, "snow")
        if not far:
            # A cord round it all, tied low.
            v = np.linspace(0.12, 0.88, 8)
            m.tube(tarp(0.52 + 0.01 * np.sin(v * 5), v) + (0, 0, 0.004), 0.006, "wool", 3, plain("#c9b98a", "wool"), caps=False)
        m.pop()
    both(a, draw)
    a.solid_poly([(-0.75, -0.3), (0.0, -0.3), (0.7, -0.1), (0.7, 0.1), (0.0, 0.25), (-0.75, 0.25)], 0.8)
    return a


ASSETS = [streetlamp, mailbox, mailbox_brick, hoop, ladder_leaning, lightbox, newspapers, cooler, trashcan, firewood, paper_bag, bicycle]
