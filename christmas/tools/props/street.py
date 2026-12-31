"""Street and yard: the sodium lamp, mailboxes, a basketball hoop, a ladder left at the gutter with the box of lights below it, papers nobody took in."""

from __future__ import annotations

import itertools

from car_seen import unseen
from card import KRAFT, carton, printed
from drape import fall, shapes
from drape import sheet as spread
from lying import combed, settle, split
from pieces import bow, mitten, ribbon, rolled, soft_box
from pressed import adorn, cap, case, plate, rounded, screw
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
    thin,
)
from things import drift, heap, icicle, line, log, ridge, turned, wire

from film import block, sack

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
        # Round as far up as anybody can get close; a strap hides where the plainer part begins.
        for z, k in ((np.array([-0.3, 9.35]), n),) if far else ((np.array([-0.3, 0.8, 1.6, 2.216]), 26), (np.linspace(2.216, 9.35, 6), 14)):
            m.tube([(0.012 * np.sin(h), 0.012 * np.cos(h * 0.7), h) for h in z], np.interp(z, (0, 9.35), (0.135, 0.095)), "wood_raw", k, (0.4, 0.36, 0.32, 0.4), caps=far or z[-1] > 9)
        heap(m, (0, 0, 9.34), 0.105, 0.11, far, 1)
        # The arm: a tube swept up and out from two clamps.
        arm = clay.smooth([(0, -0.1, 7.5), (0, -0.5, 7.86), (0, -1.05, 8.12), (0, -reach + 0.3, high + 0.02)], 6 if far else 16)
        m.tube(arm, 0.031, "metal", 5 if far else 12, (0.42, 0.42, 0.43, 0.2), caps=False)
        m.tube([(0, -0.1, 7.05), (0, -0.52, 7.86)], 0.014, "metal", 4 if far else 6, (0.4, 0.4, 0.41, 0.2), caps=False)
        top = arm[2 if far else 5 :].copy()
        top[:, 2] += 0.026
        ridge(m, top, 0.055, 0.045, far, 2)
        m.push((0, -reach - 0.02, high), pitch=4)
        lay(m, f, 130 if far else 900, "metal", (0.42, 0.42, 0.42), paint, glow=lambda p, q: 3.0 - 7 * np.clip(np.hypot(p[:, 0], p[:, 2] - 0.09) - 0.05, 0, 0.25), far=far)
        snowed(m, f, 60 if far else 340, white, far)
        m.pop()
        # Pipe, straps, a band with a number no one can read, a transformer's place left empty.
        pipe = [(0.128, 0.05, -0.1), (0.1224, 0.0472, 2.23), (0.118, 0.045, 4.0), (0.112, 0.04, 7.3)]
        if far:
            m.tube([pipe[0], *pipe[2:]], 0.025, "metal", 4, (0.36, 0.36, 0.37, 0.4), caps=False)
        else:  # Two lengths, screwed into a sleeve.
            m.tube(pipe[:2], 0.025, "metal", 14, (0.36, 0.36, 0.37, 0.4), caps=False)
            m.tube(pipe[1:], 0.025, "metal", 8, (0.36, 0.36, 0.37, 0.4), caps=False)
            m.lathe([(0.0255, 2.262), (0.0295, 2.268), (0.0295, 2.332), (0.0255, 2.338)], "metal", 14, (0.1222, 0.0471, 0), (0.33, 0.33, 0.34, 0.4))
        if not far:
            wire(m, [(0.112, 0.04, 7.28), (0.115, 0.03, 7.42), (0.09, -0.06, 7.5), (0.03, -0.14, 7.42), (0.01, -0.13, 7.53)], 0.009, far, "#141416")
            for h in (0.7, 2.2, 3.7, 5.2, 6.7):
                r = np.interp(h, (0, 9.35), (0.137, 0.097))
                m.lathe([(r + 0.001, h), (r + 0.004, h + 0.002), (r + 0.004, h + 0.03), (r + 0.001, h + 0.032)], "metal", 28 if h < 3 else 14, tint=(0.35, 0.35, 0.36, 0.3))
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
    a.solid_circle((0, 0), 0.14)
    a.sound("hum", (0, -reach, high))
    return a


def box_body(m: Fine, far: bool, tint: tuple[float, ...], long: float = 0.49, wide: float = 0.17, tall: float = 0.225, digits: str = "") -> None:
    """The arched tin box, its floor on z = 0, door toward -y: rolled sheet with pressed ribs, a door with a turned rim on a hinge, the latch over it. digits: stuck on its side."""
    r = wide / 2
    tin = np.array(tint)
    if far:
        prof = [(-r, 0.0), (r, 0.0), *[(r * np.cos(t), tall - r + r * np.sin(t)) for t in np.linspace(0, np.pi, 5)]]
        k = len(prof)
        ring = lambda y: np.array([(x, y, z) for x, z in prof])
        m.add(np.vstack([ring(-long / 2), ring(long / 2)]), [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], "metal", tint, smooth=True)
        m.add(ring(long / 2), [range(k)[::-1]], "metal", tint)
        m.add(ring(-long / 2), [range(k)], "metal", tint)
        return
    shape = lambda s, n=11: np.array([(-r * s + 0.006, 0.0 - (s - 1) * 0.08), (r * s - 0.006, 0.0 - (s - 1) * 0.08), (r * s, 0.006), *[(r * s * np.cos(t), tall - r + r * s * np.sin(t)) for t in np.linspace(0, np.pi, n + 1)], (-r * s, 0.006)])
    y0, y1 = -long / 2, long / 2
    # The barrel with two ribs rolled into it: each ring of the sheet carries its own outward normal, so that light runs along the crown.
    base = shape(1.0, 12)
    d = np.roll(base, -1, 0) - np.roll(base, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], -1) / np.linalg.norm(d, axis=1, keepdims=True)
    k = len(base)
    dent = lambda x, y, z: 0.013 * np.exp(-(((y - 0.07) / 0.06) ** 2 + ((z - 0.13) / 0.045) ** 2)) * (x > 0) + 0.008 * np.exp(-(((y + 0.12) / 0.05) ** 2 + ((z - 0.19) / 0.04) ** 2)) * (x < 0)
    ys = [(y0, 0), (y0 + 0.13, 0), (y0 + 0.137, 1), (y0 + 0.147, 1), (y0 + 0.154, 0), (0.07, 0), (y1 - 0.094, 0), (y1 - 0.087, 1), (y1 - 0.077, 1), (y1 - 0.07, 0), (y1, 0)]
    v, normal, col = [], [], []
    for y, out in ys:
        p = base + n * (0.0035 * out)
        x = p[:, 0] - np.sign(p[:, 0]) * dent(p[:, 0], y, p[:, 1])
        v.append(np.stack([x, np.full(k, y), p[:, 1]], -1))
        normal.append(np.stack([n[:, 0], np.zeros(k), n[:, 1]], -1))
        # Rust creeps up from the floor's seam; the crown is bleached.
        rust = np.clip((0.03 - p[:, 1]) / 0.03, 0, 1)[:, None] * (0.45 + 0.35 * np.sin(y * 31))
        col.append(np.c_[tin[:3] * (0.82 + 0.35 * np.clip(p[:, 1:] / tall, 0, 1)) * (1 - rust) + np.array((0.28, 0.14, 0.08)) * rust, np.full(k, 0.3)])
    faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)[::-1] for j in range(len(ys) - 1) for i in range(k)]
    adorn(m, np.vstack(v), faces, np.vstack(normal), "metal", np.vstack(col))
    m.push((0, 0, 0), yaw=180)
    plate(m, shape(1.02), -y1 - 0.004, -y1 + 0.012, 0.003, "metal", tuple(tin * (0.9, 0.9, 0.9, 1)), back=False)
    m.pop()
    # Door: its rim turned over the barrel, its face pressed inward, a shade off true.
    m.push((0, 0, 0), roll=0.6, pitch=-0.8)
    plate(m, shape(1.045), y0 - 0.012, y0 + 0.020, 0.0045, "metal", tuple(tin * (1.05, 1.05, 1.05, 1)), back=False)
    inner = (shape(1.0) - (0, tall / 2)) * 0.82 + (0, tall / 2)
    plate(m, inner, y0 - 0.0165, y0 - 0.010, 0.0035, "metal", tuple(tin * (0.96, 0.96, 0.96, 1)), back=False)
    m.pop()
    dull = (0.34, 0.33, 0.33, 0.3)
    case(m, (-0.014, y0 - 0.032, tall - 0.034), (0.014, y0 - 0.014, tall + 0.014), 0.004, "metal", dull)
    case(m, (-0.012, y0 - 0.020, tall + 0.006), (0.012, y0 + 0.030, tall + 0.013), 0.002, "metal", dull)
    m.tube([(-0.026, y0 - 0.014, 0.088), (-0.024, y0 - 0.032, 0.086), (0.024, y0 - 0.032, 0.086), (0.026, y0 - 0.014, 0.088)], 0.0038, "metal", 5, dull, caps=False)
    m.tube([(-r * 0.95, y0 - 0.004, -0.002), (r * 0.95, y0 - 0.004, -0.002)], 0.0045, "metal", 6, dull)
    if digits:  # Bought by the piece, black on silver, one of them slipped.
        from kerb import write
        for s in (-1, 1):
            m.push((s * (r + 0.0012), 0, 0), yaw=90 * s)
            for i, ch in enumerate(digits):
                x = 0.02 + 0.045 * i - 0.045 * len(digits) / 2 + (0.06 if s > 0 else 0.05)
                z = 0.066 - 0.006 * (i == 1)
                m.poly([(x - 0.004, -0.0008, z - 0.008), (x + 0.034, -0.0008, z - 0.008), (x + 0.034, -0.0008, z + 0.052), (x - 0.004, -0.0008, z + 0.052)], "paper", plain("#b4b1a6", "paper"))
                write(m, ch, x + 0.004, z, -0.0016, 0.044, "paper", plain("#17181a", "paper"), 0.2)
            m.pop()


def flag(m: Fine, x: float, up: bool = True) -> None:
    """Pressed red tin on a rivet."""
    m.push((x, 0.0, 0.13), pitch=0 if up else 88, yaw=0)
    m.push((0.004, 0, 0), yaw=90)
    red = plain("#b01c18", "paint")
    plate(m, rounded(-0.012, -0.03, 0.012, 0.25, 0.006, 1), 0.0, 0.004, 0.0012, "paint", red)
    plate(m, rounded(-0.012, 0.185, 0.078, 0.25, 0.010, 2), -0.0006, 0.0046, 0.0012, "paint", red)
    # A strip of the stuff that throws a lamp back, on both its sides, so that whoever brings the post finds it in the dark.
    for s in (1, -1):
        m.poly([(x, -0.0012 if s > 0 else 0.0052, z) for x, z in ((-0.004, 0.196), (0.070, 0.196), (0.070, 0.239), (-0.004, 0.239))][::s], "cat_eye", plain("#c01a14"))
    screw(m, 0.0, -0.012, 0.0, 0.007, "metal", (0.4, 0.4, 0.4, 0.2))
    m.pop()
    m.pop()


def mailbox() -> Asset:
    """Dented tin on a cedar post with a brace; the flag is up: somebody's cards never went out."""
    a = Asset("mailbox")

    def draw(m: Fine, far: bool) -> None:
        tin = (0.72, 0.72, 0.7, 0.3)
        wood = (0.5, 0.45, 0.4, 0.4)
        m.push(yaw=0, roll=1.8, pitch=-1)
        post = m.box if far else (lambda lo, hi, *q: case(m, lo, hi, 0.007, *q))
        post((-0.05, -0.02, -0.12), (0.05, 0.08, 1.06), "wood_raw", wood)
        post((-0.045, -0.25, 1.0), (0.045, 0.2, 1.045), "wood_raw", wood)
        if not far:
            m.push((0, -0.015, 0.7), pitch=33)
            case(m, (-0.032, -0.028, 0.0), (0.032, 0.03, 0.36), 0.006, "wood_raw", wood)
            m.pop()
            # A crack down the post, two bolts through the brace, a cable staple nobody pulled.
            for x0, z0, x1, z1, w in ((-0.012, 0.30, -0.004, 0.52, 0.0035), (-0.004, 0.52, -0.010, 0.70, 0.0026), (0.022, 0.12, 0.020, 0.34, 0.0024)):
                m.poly([(x0 - w, -0.0208, z0), (x0 + w, -0.0208, z0), (x1 + w * 0.4, -0.0208, z1), (x1 - w * 0.4, -0.0208, z1)], "rubber", (0.35, 0.3, 0.28, 0))
            for z in (0.735, 0.770):
                screw(m, 0.0, z - 0.09, -0.021, 0.008, "metal", (0.26, 0.2, 0.16, 0.4))
        m.push((0, 0, 1.05), yaw=-2)
        box_body(m, far, tin, digits="17")
        if not far:
            flag(m, 0.099)

        # A loaf of snow, thickest behind the ridge's middle, lapping over the door; down each side it thins out where it slid.
        def loaf(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            ease = lambda x: x + 0.13 * np.sin(2 * np.pi * x) * -1
            u, v = ease(u), ease(v)
            t, y = np.pi * (0.17 + 0.66 * u) + 0.05 * np.sin(v * 9), -0.262 + 0.51 * v + 0.012 * np.sin(u * 8)
            e = np.minimum(np.minimum(v, 1 - v) * 0.51, np.minimum(u, 1 - u) * 0.19) / 0.050
            k = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1))
            r = 0.087 + (0.022 + 0.078 * np.sin(t) ** 3) * k * (1 + 0.13 * np.sin(y * 13 + 1) + 0.06 * np.sin(y * 31))
            return np.stack([r * np.cos(t), y, 0.14 + r * np.sin(t) - 0.004 * (e < 1e-6)], -1)
        m.grid(lambda u, v: loaf(1 - u, v), 4 if far else 13, 3 if far else 17, "snow")
        m.pop()
        drift(m, (0.05, 0.06), 0.30, 0.13, far, 9, at=(0, 0.03, 0))
        if not far:
            cap(m, np.array([(-0.04, -0.245), (0.04, -0.245), (0.04, -0.235), (-0.04, -0.235)]), 1.045, 0.010, far, 2, 0.002, bites=0)
        # A red bow, tied on for the season: a ribbon round the post, over the brace.
        if not far:
            red = plain("#a01c1e", "cloth_plain")
            for q in ([(-0.052, -0.022, 0.60), (0.052, -0.022, 0.60)], [(0.052, -0.022, 0.60), (0.052, 0.082, 0.60)], [(0.052, 0.082, 0.60), (-0.052, 0.082, 0.60)], [(-0.052, 0.082, 0.60), (-0.052, -0.022, 0.60)]):
                p, w = np.array(q), np.array((0, 0, 0.0175))
                m.poly([p[0] - w, p[1] - w, p[1] + w, p[0] + w], "cloth_plain", red)
            m.push((0, -0.022, 0.60))
            bow(m, 0.115, "cloth_plain", red, 0.036, (0.16, 0.20))
            m.pop()
        m.pop()
    both(a, draw)
    a.solid_circle((0, 0.03), 0.07, 1.2)
    return a


def mailbox_brick() -> Asset:
    a = Asset("mailbox_brick")

    def draw(m: Fine, far: bool) -> None:
        brick = (0.5, 0.5, 0.5, 0.2)
        cast = (0.55, 0.53, 0.5, 0.3)
        if far:
            m.box((-0.3, -0.3, -0.12), (0.3, 0.3, 1.24), "brick", brick, skip="b")
            m.box((-0.345, -0.345, 1.24), (0.345, 0.345, 1.32), "concrete", cast)
        else:
            # Walls cut up, so that a lamp's light falls off across them; the mouth of the box and the paper's slot are real holes.
            holes = [(-0.098, 0.852, 0.098, 1.112), (-0.12, 0.52, 0.12, 0.68)]
            zs = [-0.12, 0.2, 0.52, 0.68, 0.852, 1.112, 1.24]
            for turn in range(4):
                m.push(yaw=90 * turn)
                xs = [-0.3, -0.12, -0.098, 0.098, 0.12, 0.3] if turn == 0 else [-0.3, 0.0, 0.3]
                for x0, x1 in itertools.pairwise(xs):
                    for z0, z1 in itertools.pairwise(zs):
                        if turn == 0 and any(h[0] <= x0 and x1 <= h[2] and h[1] <= z0 and z1 <= h[3] for h in holes):
                            continue
                        m.poly([(x0, -0.3, z0), (x1, -0.3, z0), (x1, -0.3, z1), (x0, -0.3, z1)], "brick", brick)
                m.pop()
            for (x0, z0, x1, z1), deep in zip(holes, (0.05, 0.26), strict=True):
                dark = (0.3, 0.29, 0.28, 0.3)
                for q in ([(x0, -0.3, z0), (x0, -0.3 + deep, z0), (x1, -0.3 + deep, z0), (x1, -0.3, z0)], [(x0, -0.3, z1), (x1, -0.3, z1), (x1, -0.3 + deep, z1), (x0, -0.3 + deep, z1)],
                          [(x0, -0.3, z0), (x0, -0.3, z1), (x0, -0.3 + deep, z1), (x0, -0.3 + deep, z0)], [(x1, -0.3, z0), (x1, -0.3 + deep, z0), (x1, -0.3 + deep, z1), (x1, -0.3, z1)]):
                    p = np.array(q)
                    mid = np.array(((x0 + x1) / 2, -0.3 + deep / 2, (z0 + z1) / 2))
                    m.poly(q if np.cross(p[1] - p[0], p[2] - p[0]) @ (mid - p.mean(0)) > 0 else q[::-1], "concrete", dark)
                m.poly([(x0, -0.3 + deep, z0), (x1, -0.3 + deep, z0), (x1, -0.3 + deep, z1), (x0, -0.3 + deep, z1)], "concrete", (0.16, 0.15, 0.15, 0.3))
            # Cast cap in two steps, a chip off one corner of it.
            case(m, (-0.325, -0.325, 1.225), (0.325, 0.325, 1.275), 0.008, "concrete", cast, skip="t")
            case(m, (-0.345, -0.345, 1.258), (0.345, 0.345, 1.32), 0.010, "concrete", cast)
        # The box let into it, only its door and a frame to be seen.
        m.push((0, -0.105, 0.86))
        box_body(m, far, plain("#26282b", "metal"), 0.46, 0.18, 0.24)
        m.pop()
        if not far:
            m.push((0.13, -0.315, 0.82))
            flag(m, 0.05, False)
            m.pop()
            # A frame round the paper's slot, a paper in it since this morning, and a cast number plate, blank with frost.
            for lo, hi in (((-0.140, 0.500), (0.140, 0.522)), ((-0.140, 0.678), (0.140, 0.700)), ((-0.140, 0.516), (-0.118, 0.684)), ((0.118, 0.516), (0.140, 0.684))):
                case(m, (lo[0], -0.314, lo[1]), (hi[0], -0.296, hi[1]), 0.004, "concrete", cast, skip="k")
            m.push((0.012, -0.092, 0.5605), yaw=3, roll=40)
            rolled(m, 0.0385, 0.215)
            m.pop()
            plate(m, rounded(-0.09, 0.735, 0.09, 0.805, 0.014, 2), -0.310, -0.299, 0.004, "metal", (0.24, 0.23, 0.22, 0.3), back=False)
            for x in (-0.076, 0.076):
                screw(m, x, 0.770, -0.310, 0.005, "metal", (0.4, 0.38, 0.36, 0.2))
            ridge(m, line((-0.115, -0.306, 0.522), (0.10, -0.306, 0.522), 7), 0.03, 0.022, far, 4)
        cap(m, rounded(-0.342, -0.342, 0.342, 0.342, 0.02, 2), 1.318, 0.125, far, 6, 0.022, (0.10, 0.15))
        drift(m, 0.3, 0.34, 0.13, far, 20, 0.35)
    both(a, draw)
    a.solid_box(-0.3, -0.3, 0.3, 0.3, 1.4)
    return a


def hoop() -> Asset:
    """Beside the drive, facing the street; the net has frozen stiff."""
    a = Asset("hoop")

    def draw(m: Fine, far: bool) -> None:
        n = 5 if far else 16
        black = plain("#23262a", "metal")
        m.tube([(0, 0, -0.1), (0, 0, 2.75), (0, -0.12, 3.15), (0, -0.45, 3.5)] if not far else [(0, 0, -0.1), (0, 0, 2.8), (0, -0.45, 3.5)], 0.045, "metal", n, black)
        m.tube([(0, 0, 2.3), (0, -0.55, 2.98)], 0.02, "metal", 4 if far else 10, black)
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
                m.tube([(s * 0.05, 0.02, 3.02), (s * 0.3, y + 0.03, 3.3)], 0.013, "metal", 8, black)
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
            t = np.linspace(-np.pi / 2, np.pi / 2, 15)
            m.lathe([(0.12 * np.cos(u), 0.12 * np.sin(u)) for u in t], "rubber", 34, (0.42, -0.5, 0.045), plain("#9a4a1e", "rubber"))
            heap(m, (0.42, -0.5, 0.1), 0.108, 0.1, far, 8, n=34)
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
            m.tube([(-w(z), 0, z), (w(z), 0, z)], 0.0165, "wood_raw", 4 if far else 12, wood, caps=False)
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
            red = plain("#8c2430", "wool")
            k = 0.2 + 4 * 0.3  # Folded over the fifth rung, its cuff on this side.
            m.push((0.09, -out + np.sin(np.radians(lean)) * k, np.cos(np.radians(lean)) * k), yaw=4)
            mitten(m, [(0, -0.044, -0.086), (0, -0.034, -0.024), (0, 0.0, 0.0335), (0, 0.034, -0.022), (0, 0.040, -0.106)], 1.0, red, plain("#c9c0ac", "wool"), 1, 0.28)
            m.pop()
    both(a, draw)
    sockets(a, strung, 0)
    a.solid_poly([(-0.27, -out - 0.06), (0.27, -out - 0.06), (0.24, 0.02), (-0.24, 0.02)])
    return a


def sockets(a: Asset, many: list[tuple[np.ndarray, np.ndarray, int]], string: int, dead: tuple[int, ...] = ()) -> None:
    """Green sockets on the near mesh and a C9 in each."""
    for q, d, i in many:
        a.near.tube([q - d * 0.004, q + d * 0.034], [0.0105, 0.0125], "plastic", 8, plain("#173a22"))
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
        from kerb import write
        m.push((0, 0, -0.03), yaw=0, roll=2)
        first = len(m.faces)
        box = carton(m, (0.52, 0.40, 0.31), plain(KRAFT, "paper"), far, True, (0.8, 0.35, -0.9, 1.1), lambda q: 0.6 + 0.4 * np.clip((q[:, 2] - 0.01) / 0.11, 0, 1))
        if not far:
            old = len(m.faces)
            write(m, "XMAS LITES", -0.215, 0.115, -0.2012, 0.062, "paper", plain("#1f2a55", "paper"), 0.17, 0.55, np.random.default_rng(3))
            printed(m, old, box, 0.40)
            # An hour's snow on the flaps that lie open to it; over the bulbs it has gone to water.
            v, q = shapes(m, range(first, old))
            settle(m, v, q, 0.022, 0.045, 0.80, 0.05, 0.04, 6, lambda x, y, z: ((np.abs(x) > 0.27) | (np.abs(y) > 0.21)) * 1.0, wide=0.09)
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
            # Spare bulbs in their sleeve, four windows, one of them empty.
            m.box((-0.09, -0.055, 0), (0.09, 0.055, 0.036), "paper", plain("#8a2420", "paper"), skip="b")
            for i, col in enumerate(("#a02018", "#1d3f8c", None, "#c9861c")):
                x = -0.063 + 0.042 * i
                m.poly([(x - 0.015, -0.034, 0.0363), (x + 0.015, -0.034, 0.0363), (x + 0.015, 0.034, 0.0363), (x - 0.015, 0.034, 0.0363)], "paper", plain("#17120f", "paper"))
                if col:
                    m.push((x, -0.022, 0.0365), pitch=-90)
                    m.lathe([(0.0, 0.0), (0.006, 0.003), (0.0105, 0.016), (0.008, 0.032), (0.005, 0.036), (0.006, 0.037), (0.006, 0.048), (0, 0.048)], "glaze", 8, tint=plain(col, "glaze"))
                    m.pop()
            m.pop()
    both(a, draw)
    sockets(a, many, 1, (4, 17))
    return a


def newspapers() -> Asset:
    """Five days of them, thrown from a bicycle: the last two on top, one still in its bag, the oldest only a swelling in the snow. Snow lies along the backs of all."""
    a = Asset("newspapers")

    def draw(m: Fine, far: bool) -> None:
        r, long, n = 0.043, 0.29, 7 if far else 16
        for i, (x, y, yaw, sunk, thick) in enumerate(((0.02, -0.16, 22, 0.006, 0.012), (-0.36, 0.1, -48, -0.004, 0.02), (0.38, 0.16, 74, -0.02, 0.028), (0.1, 0.4, -14, -0.034, 0.034), (-0.24, -0.46, 52, -0.046, 0.034))):
            m.push((x, y, r + sunk), yaw=yaw, pitch=(1.5, -2, 3, -1, 2)[i], roll=37 * i)
            m.push((0, long / 2, 0))
            rolled(m, r, long, far, n, band=i != 1)
            m.pop()
            if i == 1:  # in its bag, twisted shut at one end
                m.push((0, -long / 2, 0), pitch=-90)
                m.lathe([(r * 1.07, -0.006), (r * 1.09, 0.1), (r * 1.07, long - 0.03), (r * 0.72, long + 0.02), (0.009, long + 0.05), (0.014, long + 0.07), (0.028, long + 0.1)], "plastic", n, tint=plain("#4a6a96"))
                m.pop()
            m.pop()
            # What has fallen on it since lies along its back, thin at both ends, and slides off at the sides.
            m.push((x, y, r + sunk), yaw=yaw, pitch=(1.5, -2, 3, -1, 2)[i])
            nu, nv = (5, 4) if far else (15, 8)
            u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1), indexing="ij")
            ends = 1 - 0.75 * np.abs(u) ** 5
            wide = np.radians(48 + 9 * i) * (0.86 + 0.12 * np.sin(u * 5 + i * 2) + 0.06 * np.sin(u * 13 + i)) * (1 - 0.35 * np.abs(u) ** 6)
            over = r + 0.0015 + thick * ends * np.cos(v * np.pi / 2) ** 0.7 * (1 + 0.16 * np.sin(u * 7 + i))
            q = np.stack([over * np.sin(v * wide), u * (long / 2 - 0.004 * i), over * np.cos(v * wide)], -1).reshape(-1, 3)
            rim = 0.5 * np.minimum(1, np.minimum(1 - np.abs(v), (1 - np.abs(u)) * 3.2) / 0.55)
            k = nv + 1
            m.add(q, [(c * k + d, c * k + d + 1, (c + 1) * k + d + 1, (c + 1) * k + d) for c in range(nu) for d in range(nv)], "snow", np.stack([np.full(rim.size, 0.47), np.full(rim.size, 0.47), rim.ravel(), np.zeros(rim.size)], -1), smooth=True)
            m.pop()
            if i > 1:  # and the oldest have drifted in
                heap(m, (x, y, 0.0), (0.09 + 0.03 * i, 0.12 + 0.03 * i), 0.018 + 0.012 * i, far, i + 3)
    both(a, draw)
    return a


def cooler() -> Asset:
    """Set out on the step because the refrigerator was full: red, white lid, bottles stuck in the snow beside it."""
    a = Asset("cooler")

    def draw(m: Fine, far: bool) -> None:
        red, white = plain("#a5241f"), plain("#d6d2c8")
        soft_box(m, (-0.29, -0.17, -0.02), (0.29, 0.17, 0.302), 0.030, "plastic", red, far, 3)
        m.push((0, 0, 0.298), roll=1.2)
        soft_box(m, (-0.303, -0.183, 0.0), (0.303, 0.183, 0.062), 0.024, "plastic", white, far, 3)
        if far:
            m.snow([(-0.285, -0.165, 0.062), (0.285, -0.165, 0.062), (0.285, 0.165, 0.062), (-0.285, 0.165, 0.062)], 0.07, 0.006, 0.4, 0.006, 3)
        else:
            # Pressed in: a tray on its lid, for cups. The snow has a dent where somebody put one.
            u, w = np.meshgrid(np.linspace(-0.285, 0.285, 20), np.linspace(-0.165, 0.165, 12), indexing="ij")
            v = np.stack([u, w, np.full(u.shape, 0.0615)], -1).reshape(-1, 3)
            settle(m, v, [(i * 12 + j, (i + 1) * 12 + j, (i + 1) * 12 + j + 1, i * 12 + j + 1) for i in range(19) for j in range(11)], 0.062, 0.030, 0.7, 0.02, 0.06, 3, lambda x, y, z: 1 - 1.2 * (np.hypot(x - 0.13, y + 0.04) < 0.055))
            m.lathe([(0.0, 0.0), (0.046, 0.0), (0.050, 0.012), (0.053, 0.030)][::-1], "snow", 12, (0.13, -0.04, 0.064))
        m.pop()
        if not far:
            soft_box(m, (-0.235, -0.176, 0.045), (0.235, -0.160, 0.238), 0.007, "plastic", plain("#8e1e1a"), steps=1)
            for s in (-1, 1):  # Handles that swing, on bosses.
                for y in (-0.082, 0.082):
                    m.push((s * 0.289, y, 0.205), roll=90 * s)
                    m.lathe([(0.017, 0.0), (0.017, 0.008), (0.013, 0.012), (0.0, 0.012)], "plastic", 10, tint=white)
                    m.pop()
                m.tube(clay.smooth([(s * 0.297, -0.082, 0.205), (s * 0.312, -0.080, 0.150), (s * 0.322, -0.045, 0.118), (s * 0.322, 0.045, 0.118), (s * 0.312, 0.080, 0.150), (s * 0.297, 0.082, 0.205)], 13), 0.0075, "plastic", 7, white)
            soft_box(m, (-0.032, -0.194, 0.262), (0.032, -0.178, 0.332), 0.007, "plastic", white, steps=1)
            m.push((0.24, -0.171, 0.035), pitch=90)  # The plug it drains by.
            m.lathe([(0.014, 0.0), (0.014, 0.010), (0.009, 0.013), (0.0, 0.013)], "plastic", 9, tint=white)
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
    return a


def trashcan() -> Asset:
    """Ribbed zinc, kicked in twice, rust along the bottom; the lid sits askew under a load of snow that has begun to slide, its handle just showing."""
    a = Asset("trashcan")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(6)
        n = 9 if far else 48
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
            # Pressed ribs, each four flats round: their backs and their valleys are as wide as the way between.
            groove = lambda t, z: dent(t, z) + 0.0068 * np.clip(1.5 * np.cos(np.pi * (t / (2 * np.pi) * n - 1)), -1, 1)
            turned(m, [(0.226, -0.04), (0.233, 0.066), (0.239, 0.072), (0.239, 0.080), (0.226, 0.092)], "metal", n, zinc, dent)
            turned(m, [(0.2315, 0.066), (0.239, 0.20), (0.247, 0.34), (0.255, 0.47), (0.2635, 0.602)], "metal", 2 * n, zinc, groove)
            turned(m, [(0.262, 0.585), (0.271, 0.592), (0.273, 0.600), (0.269, 0.607), (0.270, 0.640), (0.277, 0.644), (0.277, 0.652), (0.270, 0.655)], "metal", 32, zinc, dent)
            # The seam down one side where the sheet was joined.
            m.push(yaw=118)
            for z0, z1, r in ((0.09, 0.34, 0.241), (0.34, 0.585, 0.256)):
                case(m, (r - 0.001, -0.007, z0), (r + 0.010, 0.007, z1), 0.002, "metal", (0.36, 0.36, 0.37, 0.4), skip="l")
            m.pop()
        m.push((0.014, -0.01, 0.652), roll=5, pitch=-4)
        turned(m, [(0.288, -0.04), (0.0, 0.07)] if far else [(0.281, -0.036), (0.284, -0.043), (0.292, -0.043), (0.2955, -0.036), (0.2935, 0.000), (0.287, 0.008), (0.262, 0.012), (0.255, 0.019), (0.20, 0.042)], "metal", 9 if far else 32, lambda t, z, r: zinc(t, z + 0.7, r) * 1.05)
        if not far:
            m.tube(clay.smooth([(-0.070, 0, 0.040), (-0.066, 0, 0.098), (-0.045, 0, 0.128), (0.045, 0, 0.130), (0.066, 0, 0.098), (0.070, 0, 0.040)], 13), 0.0075, "metal", 8, (0.36, 0.36, 0.37, 0.3), caps=False)

        def load(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            t, q = u * 2 * np.pi, 1 - v
            # Slid a little toward the front, where it hangs over the edge.
            r = q**0.75 * (0.272 + 0.028 * np.cos(t + 1.3) + 0.012 * np.sin(3 * t + 1) + 0.008 * np.sin(7 * t))
            z = 0.018 + 0.100 * np.clip(1 - q**4, 0, 1) ** 0.6 * (1 + 0.24 * np.cos(t + 1.0) * q + 0.07 * np.sin(3 * t) * q) - 0.03 * np.clip(np.cos(t + 1.3), 0, 1) * q**6
            return np.stack([r * np.cos(t), r * np.sin(t), z], -1)
        first = len(m.faces)
        m.grid(load, 8 if far else 26, 1 if far else 8, "snow")
        combed(m, first)
        m.pop()
        if not far:
            for s in (-1, 1):
                case(m, (min(s * 0.250, s * 0.270), -0.075, 0.46), (max(s * 0.250, s * 0.270), 0.075, 0.505), 0.004, "metal", (0.3, 0.3, 0.31, 0.3), skip="l" if s > 0 else "r")
                m.push(yaw=90 * s)
                for x in (-0.062, 0.062):
                    screw(m, x, 0.483, -0.270, 0.006, "metal", (0.4, 0.38, 0.36, 0.3))
                m.pop()
                m.tube([(s * 0.262, -0.055, 0.485), (s * 0.292, -0.05, 0.405), (s * 0.292, 0.05, 0.405), (s * 0.262, 0.055, 0.485)], 0.0065, "metal", 6, (0.36, 0.36, 0.37, 0.3), caps=False)
        drift(m, 0.225, 0.26, 0.12, far, 5)
    both(a, draw)
    a.solid_circle((0, 0), 0.26, 0.8)
    return a


def stump(m: Fine, r: float, z0: float, z1: float, n: int = 26) -> None:
    """A block to split on: bark with the swells of its roots, its rim knocked off all round, and years of the hatchet across its top."""
    t = np.arange(n) / n * 2 * np.pi
    lobe = 1 + 0.030 * np.sin(2 * t + 0.7) + 0.016 * np.sin(3 * t + 2.0) + 0.010 * np.sin(5 * t)
    at = lambda q, z, w=1.0: np.stack([q * r * lobe**w * np.cos(t), q * r * lobe**w * np.sin(t), np.broadcast_to(z, n)], -1)
    ring = lambda rows, mat, tint: m.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(n)], mat, tint, smooth=True)
    worn = 0.010 + 0.007 * np.sin(3 * t + 1) + 0.005 * np.sin(7 * t)
    ring([at(1.10, z0, 1.6), at(1.02, z0 + 0.15), at(0.985, z1 - 0.10), at(1.0, z1 - worn)], "bark_maple", (0.5, 0.46, 0.42, 0))
    pale = np.array((0.70, 0.47, 0.28, 0.2))
    tone = np.concatenate([np.tile(pale * k, (n, 1)) for k in (0.55, 0.9, 1.0)])
    ring([at(1.0, z1 - worn), at(0.965, z1), at(0.55, z1 + 0.002)], "paper", tone)
    m.add(np.vstack([at(0.55, z1 + 0.002), [(0, 0, z1 + 0.001)]]), [(i, (i + 1) % n, n) for i in range(n)], "paper", np.vstack([np.tile(pale, (n, 1)), pale * 0.7]), smooth=True)
    rng = np.random.default_rng(3)
    for _ in range(9):  # Where the hatchet came down.
        x, y, w, long = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(0.3, 1.1), rng.uniform(0.02, 0.045)
        d, e = np.array((np.cos(w), np.sin(w))) * long, np.array((-np.sin(w), np.cos(w))) * 0.0016
        m.poly([(x - d[0], y - d[1], z1 + 0.0035), (x + e[0], y + e[1], z1 + 0.0035), (x + d[0], y + d[1], z1 + 0.0035), (x - e[0], y - e[1], z1 + 0.0035)][::1], "paper", (*(pale[:3] * 0.35), 0))


def firewood() -> Asset:
    """Split logs between two posts, 1.7 m of them: pale faces with a dark rim of bark, halves and quarters lying any way round. The hatchet is still in the block beside it, chips on the snow."""
    a = Asset("firewood")

    # A pile somebody took trouble with: every piece turned until it fitted. Its cross section is cut into as many cells as there are logs, each a hair smaller than its place, its corners taken off.
    pick = np.random.default_rng(21)
    skyline = lambda x: 0.745 + 0.035 * np.sin(x * 4.1 + 0.6) + 0.02 * np.sin(x * 9.7)
    lo, hi = np.array((-0.858, 0.048)), np.array((0.858, 0.86))
    seeds = np.array([(x + 0.07 * (j % 2) + pick.normal(0, 0.024), 0.105 + 0.124 * j + pick.normal(0, 0.018)) for j in range(7) for x in np.linspace(-0.80, 0.74, 11)])
    logs = []
    for i, c in enumerate(seeds):
        if c[1] > skyline(c[0]):
            continue
        cell = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])])
        for o in seeds[np.argsort(np.linalg.norm(seeds - c, axis=1))[1:15]]:
            d = o - c
            got = split(cell, (c + o) / 2, np.array((-d[1], d[0])))[0]
            if got is not None:
                cell = got
        cells = [cell]
        kind = "round" if pick.uniform() < 0.24 else "split"
        if kind == "split" and pick.uniform() < 0.62:  # Halves lie on each other as they fell apart.
            t = pick.uniform(0, np.pi)
            cells = [q for q in split(cell, cell.mean(0) + pick.normal(0, 0.008, 2), np.array((np.cos(t), np.sin(t)))) if q is not None]
        for cell in cells:
            cell = cell[np.linalg.norm(cell - np.roll(cell, 1, 0), axis=1) > 0.006]
            mid = cell.mean(0)
            if kind == "round":  # As large as fits.
                e = np.roll(cell, -1, 0) - cell
                r = np.min(np.abs(e[:, 0] * (mid - cell)[:, 1] - e[:, 1] * (mid - cell)[:, 0]) / np.linalg.norm(e, axis=1))
                t = np.arange(16) / 16 * 2 * np.pi
                oval, way = pick.uniform(0.03, 0.09), pick.uniform(0, np.pi)
                logs.append((mid + np.stack([np.cos(t), np.sin(t)], -1) * ((r - 0.0015) * (1 - oval * (0.5 + 0.5 * np.cos(2 * (t - way)))))[:, None], np.ones(16, bool), mid))
                continue
            a_, b_ = np.roll(cell, 1, 0) - cell, np.roll(cell, -1, 0) - cell
            # Bark on the side that was outside, one or two of its faces: there it keeps the round of the tree, the split sides are flat with sharp edges.
            out = pick.uniform(0, 6.28)
            q, bark = [], []
            for w, one, two in zip(cell, a_, b_, strict=True):
                near = np.cos(np.arctan2(w[1] - mid[1], w[0] - mid[0]) - out)
                k = 0.034 if near > 0.5 else 0.006
                one, two = (w + e * min(0.46, k / np.linalg.norm(e)) for e in (one, two))
                for t in (0, 0.5, 1) if near > 0.5 else (0, 1):
                    q.append((1 - t) ** 2 * one + 2 * t * (1 - t) * w + t * t * two)
                    bark.append(near > 0.5)
            q = np.array(q)
            q = mid + (q - mid) * (1 - 0.0022 / np.maximum(np.linalg.norm(q - mid, axis=1, keepdims=True), 1e-6))
            logs.append((q, np.array(bark), mid))
    top_ = np.array([max((q[:, 1].max() for q, _, c in logs if abs(c[0] - x) < 0.075), default=0.7) for x in np.linspace(-0.84, 0.84, 34)])

    def billet(m: Fine, far: bool, q: np.ndarray, bark: np.ndarray, mid: np.ndarray, rng: np.random.Generator) -> None:
        k = len(q)
        y0, y1 = -0.2 + rng.normal(0, 0.014), 0.2 + rng.normal(0, 0.014)
        pale = rng.uniform(0.6, 0.95)
        face = np.array((pale, pale * rng.uniform(0.62, 0.7), pale * rng.uniform(0.32, 0.4)))
        front, back = (np.stack([q[:, 0], np.full(k, y), q[:, 1]], -1) for y in (y0, y1))
        both_ = np.vstack([front, back])
        side = [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)]
        skin = [bool(bark[i] and bark[(i + 1) % k]) for i in range(k)]
        m.add(both_, [f for f, on in zip(side, skin) if on], "bark_maple", (0.55, 0.5, 0.46, 0), smooth=True)
        m.add(both_, [f for f, on in zip(side, skin) if not on], "paper", (*(face * 0.72), 0.2))
        for ring, w in ((front, 1), (back, -1)):
            if far or w < 0:  # Behind, nobody can go.
                m.add(ring, [range(k)[::w]], "paper", (*face, 0.2))
                continue
            c = np.array((mid[0], ring[0, 1], mid[1])) * (1, 1, 1) + np.array((0.12 * (ring[0, 0] - mid[0]), 0, 0.12 * (ring[0, 2] - mid[1])))
            inner = c + (ring - c) * 0.90
            shade = np.vstack([[(*(face * (0.42 if bark[i] else 0.85)), 0.4) for i in range(k)], np.tile((*face, 0.2), (k, 1)), [(*(face * 0.62), 0.3)]])
            faces = [(i, (i + 1) % k, k + (i + 1) % k, k + i)[::w] for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k)[::w] for i in range(k)]
            m.add(np.vstack([ring, inner, [c + (0, 0.0025 * w, 0)]]), faces, "paper", shade)
            if w > 0 and rng.uniform() < 0.4:  # A crack from drying, from the heart outward.
                e = inner[rng.integers(k)]
                n = np.array((-(e - c)[2], 0, (e - c)[0]))
                n *= 0.0022 / max(np.linalg.norm(n), 1e-6)
                y = np.array((0, -0.0012, 0))
                m.poly([c - n + y, e + y, c + n + y], "paper", (*(face * 0.22), 0.3))

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(22)
        for q, bark, mid in logs:
            some = np.round(np.linspace(0, len(q), min(len(q), 6 if bark.all() else 5), endpoint=False)).astype(int) if far else slice(None)
            billet(m, far, q[some], bark[some], mid, rng)
        at = np.linspace(-0.84, 0.84, 34)
        for s in (-1, 1):
            for y in (-0.12, 0.12):
                m.tube([(s * 0.89, y, -0.1), (s * 0.915, y, 1.02)], 0.026, "wood_raw", 4 if far else 12, (0.5, 0.42, 0.34, 0.2))
                heap(m, (s * 0.915, y, 1.01), 0.038, 0.05, far, s + 2)
        for y in (-0.13, 0.13):
            m.box((-0.95, y - 0.035, -0.05), (0.95, y + 0.035, 0.045), "wood_raw", (0.4, 0.34, 0.28, 0.2))
        # The snow follows the pile's own top.
        high = np.convolve(np.pad(top_, 3, "edge"), np.ones(7) / 7, "valid")

        def cap(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            x, y = -0.85 + 1.70 * u, -0.222 + 0.444 * v
            e = np.minimum(np.minimum(u, 1 - u) * 1.7, np.minimum(v, 1 - v) * 0.45) / 0.11
            k = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, 0, 1))
            return np.stack([x, y - 0.012 * np.sin(x * 11) * (v < 0.5), np.interp(x, at, high) - 0.012 + (0.12 + 0.02 * np.sin(x * 7 + 1)) * k - 0.02 * (e < 1e-6)], -1)
        m.grid(cap, 8 if far else 24, 3 if far else 8, "snow")
        ridge(m, line((-0.92, -0.2, -0.03), (0.92, -0.2, -0.03), 5 if far else 13), 0.26, 0.12, far, 8)
        # The block, the hatchet, what flew off.
        m.push((0.55, -0.72, 0))
        if far:
            log(m, (0, 0, -0.1), (0, 0, 0.3), 0.155, far, 5)
        else:
            stump(m, 0.155, -0.1, 0.3)
        heap(m, (-0.05, 0.05, 0.292), (0.085, 0.075), 0.03, far, 5)
        m.push((0.045, -0.035, 0.27), yaw=35, pitch=-24)
        m.tube([(0, 0.0, 0.085), (0.0, 0.17, 0.115), (0.0, 0.36, 0.10)], [0.012, 0.0135, 0.016], "wood_raw", 4 if far else 10, (0.78, 0.6, 0.4, 0.1))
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
    return a


def paper_bag() -> Asset:
    """A canvas paper-round bag set down by its owner, slumped round what is left in it: five papers, one fallen out; its strap trailing in the snow."""
    a = Asset("paper_bag")
    rng = np.random.default_rng(6)
    # The papers stand in it as he packed them; the canvas falls round them.
    roll = [(-0.115, 0.012, 4, -9, 0.0), (-0.040, -0.016, -5, 5, 0.012), (0.036, 0.020, 7, -4, -0.008), (0.110, -0.010, -4, 10, 0.006)]
    filling = [(*block((0.36, 0.11, 0.05), (0, 0, 0.035)),)]
    for x, y, pitch, lean, up in roll:
        n = 10
        t = np.arange(n) / n * 2 * np.pi
        c = np.vstack([np.stack([0.037 * np.cos(t), 0.037 * np.sin(t), np.full(n, z)], -1) for z in (0.03 + up, 0.31 + up)])
        m = Fine()
        m.push((x, y, 0.02), pitch=pitch, roll=lean)
        filling.append((c @ m.frames[-1][:3, :3].T + m.frames[-1][:3, 3], [tuple(range(n))[::-1], tuple(range(n, 2 * n)), *[(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]]))
    v, f = sack(filling, (0.225, 0.105), 0.265, slack=1.10, around=52, up=20, frames=60, seed=3, bend=1.4, open_=True, mass=0.35)

    def draw(m: Fine, far: bool) -> None:
        canvas, inner = plain("#b9a57c", "cloth_plain"), plain("#7a6b4e", "cloth_plain")
        m.push((0, 0, -0.018))
        if far:
            p, q = thin(v, f, 150)
            m.add(p, q.tolist(), "cloth_plain", canvas, smooth=True)
        else:
            # Damp at its foot, bleached at the folds.
            c = np.c_[np.asarray(canvas[:3]) * (0.62 + 0.38 * np.clip((v[:, 2:] - 0.02) / 0.10, 0, 1)), np.full(len(v), 0.3)]
            m.add(v, f.tolist(), "cloth_plain", c, smooth=True)
            up = v[f][:, :, 2].mean(1) > 0.13
            m.add(v, [tuple(q[::-1]) for q in f[up]], "cloth_plain", inner, smooth=True)
            rim = v[-52:]
            m.tube(np.vstack([rim, rim[:1]]), 0.0034, "cloth_plain", 4, canvas, caps=False)  # Its hem.
        for k, (x, y, pitch, lean, up) in enumerate(roll):
            m.push((x, y, 0.02), pitch=pitch, roll=lean)
            m.push((0, 0, 0.31 + up), pitch=90, roll=40 * k)
            if far:
                rolled(m, 0.036, 0.2, True)
            else:
                rolled(m, 0.036, 0.285)
            m.pop()
            m.pop()
        m.pop()
        m.push((0.33, -0.20, 0.030), yaw=64)
        rolled(m, 0.037, 0.285, far, print_="newspaper")
        m.pop()
        # The strap, sewn to both ends, fallen in front: webbing, one turn over in it.
        hi, lo = v[-52] + (0, 0, -0.018), v[-26] + (0, 0, -0.018)
        ends = [tuple(lo + (-0.002, 0, -0.03)), tuple(lo + (-0.012, -0.004, 0.0)), (-0.30, -0.05, 0.10), (-0.30, -0.17, 0.020), (-0.13, -0.27, 0.012), (0.06, -0.30, 0.016), (0.17, -0.40, 0.012), (0.36, -0.42, 0.014), (0.47, -0.22, 0.016), (0.40, -0.04, 0.05), tuple(hi + (0.014, -0.004, -0.004)), tuple(hi + (0.002, 0, -0.03))]
        # Flat on the snow, upright where it comes down from the bag.
        way = np.array([(0, 1, 0.1), (0, 1, 0.2), (0.4, 1, 0.3), (1, 0.4, 0.05), (0.3, 1, 0), (0.1, 1, 0.1), (0.2, 1, 0), (-0.4, 1, 0), (-1, 0.1, 0.05), (-0.6, 1, 0.3), (0, 1, 0.2), (0, 1, 0.1)], float)
        ribbon(m, ends, 0.040, way, "cloth_plain", canvas, 11 if far else 41)
        if not far:
            p, q = v + (0, 0, -0.018), f.tolist()
            settle(m, p, q, 0.012, 0.016, 0.62, 0.10, 0.02, 4, wide=0.03)
        drift(m, (0.20, 0.09), 0.12, 0.045, far, 7, 0.7)
    both(a, draw)
    del rng
    return a


def bicycle() -> Asset:
    """A child's red bicycle leaning on its stand, a tarpaulin thrown over the back half and the snow over that. Nose toward +x, seen from its side."""
    a = Asset("bicycle")
    r, back, front, low = 0.235, -0.44, 0.43, 0.205  # 20 inch wheels

    tarp_far = np.zeros((12, 8, 3))  # The far version wears what the near one was thrown.

    def draw(m: Fine, far: bool) -> None:
        red, black, steel = plain("#b3201c", "metal"), plain("#1d1d20", "rubber"), (0.5, 0.5, 0.52, 0)
        n = 4 if far else 10
        m.push((0, 0, -0.03), pitch=-8)

        def ring(x: float, turn: float, spokes: int) -> None:
            m.push((x, 0, r + 0.02), yaw=turn)
            t = np.linspace(0, 2 * np.pi, 13 if far else 33)
            m.tube([(r * np.cos(u), 0, r * np.sin(u)) for u in t], 0.021, "rubber", n if far or x > 0 else 7, black, caps=False)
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
        if not far:  # One clipped between the spokes, amber, to be seen from either side.
            m.push((front + 0.02, 0, r + 0.02), yaw=24)
            m.push((0.09, 0, 0.115), roll=38)
            soft_box(m, (-0.036, -0.008, -0.013), (0.036, 0.008, 0.013), 0.004, "plastic", plain("#c06a18"), steps=1)
            for q in (1, -1):
                m.poly([(x, -q * 0.0085, z) for x, z in ((-0.031, -0.009), (0.031, -0.009), (0.031, 0.009), (-0.031, 0.009))][::q], "cat_eye", plain("#d8781a"))
            m.pop()
            m.pop()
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
            m.box((x - 0.04, min(s * 0.066, s * 0.118), z - 0.011), (x + 0.04, max(s * 0.066, s * 0.118), z + 0.011), "rubber", black)
            for q in (-1, 1) if not far else ():  # Amber fore and aft in each pedal: they find a lamp.
                m.poly([(x + q * 0.0408, s * 0.092 + d * 0.019, z + e * 0.0075) for d, e in ((-1, -1), (1, -1), (1, 1), (-1, 1))][::q], "cat_eye", plain("#d8781a"))
        if not far:
            m.push((0, -0.052, 0))
            m.poly([(back - 0.03, 0, r - 0.02), (-0.03, 0, low - 0.06), (0.02, 0, low), (-0.02, 0, low + 0.062), (back, 0, r + 0.06)], "metal", red)
            m.poly([(back - 0.03, 0.002, r - 0.02), (-0.03, 0.002, low - 0.06), (0.02, 0.002, low), (-0.02, 0.002, low + 0.062), (back, 0.002, r + 0.06)][::-1], "metal", red)
            m.pop()
        m.tube([(-0.12, 0.03, low + 0.02), (-0.17, 0.2, -0.02)], 0.009, "chrome", n, steel)

        # Saddle, seat post and a reflector: what the sheet lies on, and shows through it.
        m.tube([(-0.2, 0, 0.56), (-0.207, 0, 0.625)], 0.012, "chrome", n, steel)
        m.tube([(-0.30, 0, 0.645), (-0.26, 0, 0.642), (-0.19, 0, 0.638), (-0.10, 0, 0.640), (-0.065, 0, 0.636)], [0.030, 0.046, 0.036, 0.020, 0.012], "rubber", n, black)
        m.pop()
        # The sheet, let fall over the saddle and the back wheel (drape.py), snow where it lies level enough to hold any.
        blue = plain("#46749e", "plastic")
        nu, nv = (7, 11) if far else (22, 26)
        if far:
            x = tarp_far
        else:
            # Held along its crest: down behind the back tyre, over it, up over the saddle, a little way down the top tube. What hangs to either side falls and folds as it likes.
            crest = np.array([(-0.80, 0.10), (-0.745, 0.24), (-0.70, 0.37), (-0.62, 0.48), (-0.52, 0.535), (-0.42, 0.545), (-0.345, 0.60), (-0.29, 0.70), (-0.20, 0.695), (-0.10, 0.685), (-0.03, 0.655), (0.04, 0.625)])
            run = np.r_[0, np.cumsum(np.hypot(*np.diff(crest, axis=0).T))]
            u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            wide = 1.30 * (v - 0.5)
            cx, cz = np.interp(u * run[-1], run, crest[:, 0]), np.interp(u * run[-1], run, crest[:, 1])
            # The bicycle leans, and its crest with it.
            top = cz * 0.14
            q0 = np.stack([cx + 0.04 * wide, top + wide * 0.62, cz - 0.75 * np.abs(wide) + 0.02 * np.sin(cx * 21 + 2 * v) * np.minimum(1, np.abs(wide) * 5)], -1)
            q0[..., 2] = np.maximum(q0[..., 2], 0.03)
            rest = np.stack([u * run[-1] * 1.03, wide - wide.min()], -1)
            held = (np.abs(wide) < 0.035) | ((np.abs(wide) < 0.075) & (np.abs(cx + 0.24) < 0.07))
            q0[..., 2] = np.where(held, cz - 0.10 * np.abs(wide), q0[..., 2])
            q0[..., 1] = np.where(held, top + wide, q0[..., 1])
            # Beside the crest it lies against wheel, frame and saddle, as one stout shape: spokes would let it through.
            under = Fine()
            under.push((0, 0, -0.03), pitch=-8)
            for lo, hi, e in (((-0.345, -0.075, 0.45), (-0.05, 0.075, 0.685), 0.05), ((-0.60, -0.052, -0.1), (-0.27, 0.052, 0.50), 0.03), ((-0.695, -0.048, -0.1), (-0.18, 0.048, 0.36), 0.03), ((-0.30, -0.045, -0.1), (0.24, 0.045, 0.56), 0.03), ((-0.20, -0.15, 0.10), (0.09, 0.15, 0.27), 0.04)):
                under.bevel_box(lo, hi, e, "metal")
            x = fall(q0, rest, held, onto=(np.vstack(under.verts), under.faces), floor=0.006, stiff=0.35, seconds=1.8, rounds=14, thick=0.014, seed=4)
            spread(m, x, rest, "plastic", blue, 0.004, mm=4.5)
        if not far:
            tarp_far[:] = x[np.linspace(0, nv, 12).round().astype(int)][:, np.linspace(0, nu, 8).round().astype(int)]
        else:
            q = tarp_far.reshape(-1, 3)
            f = [(k * 8 + h, k * 8 + h + 1, (k + 1) * 8 + h + 1, (k + 1) * 8 + h) for k in range(11) for h in range(7)]
            m.add(q, f, "plastic", blue, smooth=True)
            m.add(q, [g[::-1] for g in f], "plastic", blue, smooth=True)
        rows, wide = x.shape[:2]
        q = x.reshape(-1, 3)
        cells = [(k * wide + h, k * wide + h + 1, (k + 1) * wide + h + 1, (k + 1) * wide + h) for k in range(rows - 1) for h in range(wide - 1)]
        settle(m, q, cells, 0.052, 0.075 if far else 0.034, 0.52 if far else 0.60, 0.02, 0.07, 3, wide=0.05 if far else 0.09)
        for at, seed in (((back, -0.02, 0), 3), ((front + 0.02, 0.0, 0), 4)):
            drift(m, (0.10, 0.035), 0.20, 0.075, far, seed, at=at)
        if not far:
            unseen(m, (0.85, 0.45))
    both(a, draw)
    a.solid_poly([(-0.75, -0.3), (0.0, -0.3), (0.7, -0.1), (0.7, 0.1), (0.0, 0.25), (-0.75, 0.25)], 0.8)
    return a


ASSETS = [streetlamp, mailbox, mailbox_brick, hoop, ladder_leaning, lightbox, newspapers, cooler, trashcan, firewood, paper_bag, bicycle]
