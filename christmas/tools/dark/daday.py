"""The rooms one comes to first: the living room under its sheets, the kitchen with the one lamp and the one cup, the back room with the bare window and her plants. Axes of the plan, floor at 0. He left everything in good order."""

from __future__ import annotations

import math
from collections.abc import Sequence

import dacards as cards
import numpy as np
from dacloth import covered, dry_leaf, hidden, on_a_sofa, round_a_box, stands, walked
from dacloth import drop as bead
from dafit import AJAR, EYE, HIGH
from daplan import EAST, HOLES, Y0, Y1
from datape import answering, tape
from forms import bend, loops, oblong, raise_, soft
from gkitchen import clock_face, kettle, over_rail
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import hang
from small import WEAVE, blob, cable, coil, ink, write
from things import at, ball, crumple, dim, disc, grained, level, puff, quad, sofa
from walls import on

OAK: Tint = (0.36, 0.385, 0.43, 0.12)
PINE: Tint = (0.50, 0.60, 0.78, 0.14)
"""Plain boards, on `oak`: shelves and steps he knocked together."""
DUST_LINO, DUST_OAK = srgb("#6a6f60", "linoleum"), (0.33, 0.335, 0.35, 0.14)
"""Where a shoe took the dust away: the floor as it is under it."""
MOSS = srgb("#6d6251", "carpet")
"""The living room's carpet. It was green once."""
CHINA: Tint = srgb("#d9d7ce", "glaze")
CLAY = srgb("#9a5f42", "concrete")
BLACK = srgb("#17171a", "plastic")
SHUT_TAPE = srgb("#c3bba2", "cloth_plain")
STEAM: list[list[float]] = []


def woven(p: Mesh, first: int) -> None:
    grained(p, first)
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


# --- Living room
def drift(p: Mesh, board: float = 0.0135, many: int = 64000) -> None:
    """What the wind has pushed in over the sill since the door did not catch: a low bank along the threshold, and from it thin fans and streaks along the draught, that run out to single grains a metre in. One sole in the bank that goes out, one in the streaks, both nearly blown over. board: how high the sill stands, a wall's depth of it, before the carpet."""
    rng = np.random.default_rng(6)
    # Where each streak starts, how far it leans to the side in a metre, how long and how wide it is, and how much lies in it
    fans = [(-0.36, 0.10, 0.62, 0.030, 0.8), (-0.27, -0.02, 1.12, 0.036, 1.0), (-0.15, -0.12, 0.80, 0.026, 0.9), (-0.08, -0.06, 1.42, 0.042, 1.0), (0.05, -0.16, 1.02, 0.028, 0.9), (0.14, -0.05, 0.74, 0.040, 1.0), (0.25, -0.13, 1.22, 0.026, 0.8), (0.34, -0.10, 0.56, 0.034, 0.9), (0.42, -0.06, 0.34, 0.03, 0.7)]

    def tread(x: np.ndarray, y: np.ndarray, cx: float, cy: float, yaw: float) -> np.ndarray:
        a = math.radians(yaw)
        dx, dy = (x - cx) * math.cos(a) + (y - cy) * math.sin(a), -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)
        return np.exp(-((np.abs(dx) / (0.05 - 0.012 * (np.abs(dy + 0.03) < 0.03))) ** 4) - (np.abs(dy) / 0.142) ** 6)

    def lies(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How much of the carpet is white, 0 to 1 and over."""
        much = np.zeros_like(x)
        for x0, lean, long, wide, k in fans:
            mid, w, s = x0 + lean * y + 0.012 * np.sin(y * 9 + x0 * 40), wide * (0.8 + 1.5 * y), np.clip(y / long, 0, 1)
            much += k * np.exp(-(((x - mid) / w) ** 2)) * (1 - s) ** 1.1
        # Wind lays it in ripples across its way
        return (much * (0.72 + 0.28 * np.sin(38 * y + 7 * np.sin(x * 6) + 9 * x)) + 1.5 * np.exp(-((np.maximum(y - 0.09, 0) / (0.13 + 0.05 * np.sin(x * 13 + 1))) ** 2))) * (1 - 0.85 * tread(x, y, -0.12, 0.40, 8))

    def high(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The bank: steep to the door, long toward the room."""
        crest = (0.052 + 0.036 * np.exp(-(((x + 0.16) / 0.2) ** 2)) + 0.009 * np.sin(x * 17 + 2)) * (1 - 0.35 * np.clip((np.abs(x) - 0.3) / 0.15, 0, 1))
        far = 0.075 + 0.02 * np.sin(x * 15 + 1) + sum(0.30 * long * k * np.exp(-(((x - x0 - lean * y) / (wide * 1.15)) ** 2)) for x0, lean, long, wide, k in fans)
        t = np.clip((y - 0.10) / far, 0, 1)
        h = crest * np.where(y < 0.10, np.clip((y + 0.045) / 0.05, 0, 1) ** 0.6, (1 - t) ** 1.8)
        thin = 0.011 * np.clip(lies(x, y) - 0.62, 0, 0.6) * np.clip(y * 12, 0, 1)
        return h * (1 - 0.6 * tread(x, y, 0.07, 0.17, -4)) + thin + board * np.clip((0.150 - y) / 0.022, 0, 1)

    nu, nv = 89, 92
    u, v = np.meshgrid(np.linspace(-1, 1, nu), np.r_[np.linspace(-0.045, 0.06, 7), np.linspace(0.07, 0.80, nv - 7)])
    x = u * 0.436 + np.where((v > 0.05) & (np.abs(u) < 0.99), rng.uniform(-0.004, 0.004, u.shape), 0)
    v = v + np.where(v > 0.05, rng.uniform(-0.005, 0.005, u.shape), 0)
    h = high(x, v)
    cells = [(j * nu + i, j * nu + i + 1, j * nu + nu + 1 + i, j * nu + nu + i) for j in range(nv - 1) for i in range(nu - 1) if h[j : j + 2, i : i + 2].mean() - board * (v[j, i] < 0.14) > 0.0006 + 0.0075 * rng.random() ** 2]
    p.add(np.stack([x, v, h + 0.0008], -1).reshape(-1, 3), cells, "snow", PLAIN, np.stack([x, v], -1).reshape(-1, 2), True)
    # And everything beyond: shreds of it, longer than wide, side by side where much of it lies
    x, y, luck = rng.uniform(-0.445, 0.445, many) , rng.uniform(0.05, 1.37, many), rng.random(many)
    x = x * (1 + 0.45 * np.clip(y - 0.15, 0, 0.5))
    much = lies(x, y)
    keep = luck < 0.010 * np.exp(-0.9 * y) + 0.05 * np.exp(-((np.maximum(y - 0.1, 0) / 0.2) ** 2)) + 0.62 * np.clip(much, 0, 1) ** 1.35
    x, y, much = x[keep][:8200], y[keep][:8200], np.clip(much[keep][:8200], 0, 1)
    long = (0.0024 + 0.0190 * rng.random(len(x)) ** 1.5 * much) * rng.uniform(0.7, 1.3, len(x))
    wide = np.minimum(long, 0.0019 + 0.0044 * much * rng.random(len(x)))
    a = rng.normal(0.10, 0.22, len(x))  # along the draught, which bears to the left
    ahead, side = np.c_[-np.sin(a), np.cos(a)], np.c_[np.cos(a), np.sin(a)]
    z = high(x, y) + 0.0012
    mid = np.c_[x, y]
    ring = [mid + ahead * long[:, None], mid + side * wide[:, None] * 0.9 - ahead * long[:, None] * 0.2, mid - ahead * long[:, None] * 0.8, mid - side * wide[:, None] - ahead * long[:, None] * 0.1]
    each = np.stack([*(np.c_[q, z] for q in ring), np.c_[mid, z + 0.0008 + 0.42 * wide]], 1).reshape(-1, 3)
    p.add(each, [(5 * k + (i + 1) % 4, 5 * k + i, 5 * k + 4) for k in range(len(x)) for i in range(4)], "snow", PLAIN, each[:, :2], True)


def blown_in(a: Asset) -> None:
    """While one was at the far end of the house the wind has gone on: grains of it over the carpet, in ripples, as far as the way to the hall. Loose, so that it throws no shadow while it is not there."""
    p, rng, since = a.near, np.random.default_rng(31), len(a.near.verts)
    v, f = [], []
    while len(f) < 7200:
        y = 1.40 + float(rng.exponential(0.42))
        x = 0.05 - 0.20 * (y - 1.4) + float(rng.normal(0, 0.20 + 0.16 * (y - 1.4)))
        ripple = 0.5 + 0.5 * math.sin(21 * y + 5 * x + 1.5 * math.sin(6 * x))
        if y > 3.0 or not -0.46 < x < 0.80 or rng.random() > 0.05 + 0.95 * ripple**3:
            continue
        r, t = (0.0021 + 0.0062 * float(rng.random()) ** 3) * (1.15 - 0.3 * (y - 1.4)), float(rng.uniform(0, 1.5))
        k = 4 * len(v)
        q = t + np.arange(3) * 2 * math.pi / 3
        v.append(np.vstack([np.c_[x + r * np.cos(q), y + r * np.sin(q), np.full(3, 0.0014)], [(x, y, 0.0016 + 0.55 * r)]]))
        f += [(k + i, k + (i + 1) % 3, k + 3) for i in range(3)]
    p.add(np.vstack(v), f, "snow", PLAIN, np.vstack(v)[:, :2], True)
    answering(a, "blown_in", since, "comes", "deep")


def answers(a: Asset) -> None:
    """What a visitor sets off by walking, and nobody's hand does."""
    a.deed("garage", (4.75, Y0, 7.72, Y1))
    a.deed("deep", (-6.82, Y0, -4.3, 3.55))
    a.deed("deep", (4.75, Y0, 7.72, Y1))
    a.deed("deep", (0.55, 6.2, EAST, 9.5))
    a.deed("draught", (-5.7, 3.65, -3.9, 4.72))


def wall_clock(p: Mesh) -> None:
    """Oak, a glass door over the dial and one over the pendulum. He stopped it at twenty to ten, with a finger, and put a strip of cloth tape across the pendulum so that it would not swing on the way out of plumb; its key lies on top."""
    wood: Tint = (0.27, 0.29, 0.33, 0.08)
    w, z0, z1, zd = 0.14, -0.33, 0.27, 0.10
    soft(p, (-w, -0.105, z0), (w, 0, z1), 0.006, "oak", wood, "k")
    p.add(np.array([(s * q, y, z) for y in (-0.105, 0) for s, q, z in ((-1, w, z1), (1, w, z1), (1, 0.03, z1 + 0.075), (-1, 0.03, z1 + 0.075))]), [(0, 1, 2, 3), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], "oak", wood)
    soft(p, (-w - 0.018, -0.125, z1 - 0.008), (w + 0.018, 0, z1 + 0.014), 0.006, "oak", dim(wood, 1.1), "k")
    soft(p, (-w - 0.018, -0.125, z0 - 0.018), (w + 0.018, 0, z0 + 0.012), 0.006, "oak", dim(wood, 1.1), "k")
    quad(p, -w + 0.024, z0 + 0.026, w - 0.024, z1 - 0.024, "oak", dim(wood, 0.42), -0.1056)
    with at(p, (0, -0.107, zd)):
        clock_face(p, 0.098, 9, 40, ("chrome", srgb("#8f7a45", "chrome")), "#cfc6a8", 0.012, 32)
    z = -0.13  # the pendulum behind its glass
    p.tube([(0, -0.1085, -0.004), (0, -0.1085, z - 0.05)], 0.0022, "chrome", 6, srgb("#8f7a45", "chrome"), caps=False)
    with at(p, (0.004, -0.108, z - 0.062), pitch=90):
        p.lathe([(0.036, 0), (0.036, 0.003), (0.028, 0.007), (0.0005, 0.009)], "chrome", 24, tint=srgb("#9a854c", "chrome"))
    for q in (-0.062, 0.062):
        quad(p, q - 0.004, z0 + 0.03, q + 0.004, -0.008, "oak", dim(wood, 1.15), -0.112)
    with at(p, (0.004, -0.1178, z - 0.058), roll=4):
        quad(p, -0.078, -0.011, 0.078, 0.011, "cloth_plain", SHUT_TAPE)
    p.clear(points=[(-w + 0.026, -0.1235, z0 + 0.028), (w - 0.026, -0.1235, z0 + 0.028), (w - 0.026, -0.1235, z1 - 0.026), (-w + 0.026, -0.1235, z1 - 0.026)])
    for a, b, c, d in ((-w + 0.008, z0 + 0.012, -w + 0.028, z1 - 0.01), (w - 0.028, z0 + 0.012, w - 0.008, z1 - 0.01), (-w + 0.028, z0 + 0.012, w - 0.028, z0 + 0.03), (-w + 0.028, z1 - 0.028, w - 0.028, z1 - 0.01)):
        soft(p, (a, -0.1255, b), (c, -0.105, d), 0.003, "oak", wood, "k")
    with at(p, (0.052, -0.05, z1 + 0.05)), at(p, roll=-37):  # its key, on the slope
        p.tube([(0, -0.03, 0.006), (0, 0.004, 0.006)], 0.0032, "chrome", 10, srgb("#8f7a45", "chrome"))
        for s in (-1, 1):
            p.tube([(s * 0.002, -0.03, 0.006), (s * 0.012, -0.035, 0.0062), (s * 0.014, -0.045, 0.0064), (s * 0.005, -0.048, 0.0062), (0, -0.036, 0.006)], 0.0017, "chrome", 6, srgb("#8f7a45", "chrome"), caps=False)


def rolled_rug(p: Mesh, long: float) -> None:
    """Pile inward, its back out, tied with cord in three places."""
    n, t = 34, np.linspace(0.6, 5.3 * math.pi, 62)
    r = 0.030 + 0.0042 * t
    spiral = np.c_[r * np.cos(t), r * np.sin(t)]
    out = float(r[-1])
    a = np.arange(n) / n * 2 * math.pi
    ring = lambda x, k, n=n: np.c_[np.full(n, x), out * k * np.cos(a) * (1 + 0.04 * np.cos(2 * a)), out * k * np.sin(a) * (1 - 0.04 * np.cos(2 * a)) + out * 0.965]
    back = srgb("#8f7f62", "cloth_plain")
    xs = [-long / 2, *(q for c in (-0.36, 0.0, 0.37) for q in (c * long - 0.05, c * long, c * long + 0.05)), long / 2]
    loops(p, [ring(x, 0.93 if i in (2, 5, 8) else 1.0) for i, x in enumerate(xs)], "cloth_plain", back)
    for s in (-1, 1):  # its ends: a snail of pile and backing
        x = s * long / 2
        p.poly([(x, y, z) for _, y, z in (ring(x, 1.0) if s > 0 else ring(x, 1.0)[::-1])], "carpet", srgb("#5c2f2a", "carpet"))
        v = np.vstack([np.c_[np.full(62, x + s * 0.0012), spiral * k + (0, out * 0.965)] for k in (0.985, 1.05)])
        f = [(i, i + 1, 63 + i, 62 + i) for i in range(61)]
        p.add(v, [q[::-1] for q in f] if s > 0 else f, "cloth_plain", dim(back, 1.15))
    for c in (-0.36, 0.0, 0.37):
        q = ring(c * long, 0.955)
        p.tube(np.vstack([q, q[:1]]), 0.0036, "cloth_plain", 6, srgb("#c0b48e", "cloth_plain"), caps=False)
        for s in (-1, 1):
            p.tube(bend([(c * long, 0.0, out * 1.925), (c * long + s * 0.026, 0.02 * s, out * 1.95), (c * long + s * 0.05, 0.045 * s, out * 1.86)], 3), 0.003, "cloth_plain", 5, srgb("#c0b48e", "cloth_plain"))


def dents(p: Mesh, spots: Sequence[tuple[float, float]], tint: Tint, r: float = 0.021) -> None:
    """Four feet stood here for years: the pile is pressed to the ground and does not come back."""
    n = 14
    for x, y in spots:
        t = np.arange(n) / n * 2 * math.pi
        ring = lambda k, x=x, y=y, t=t: np.c_[x + r * k * np.cos(t), y + r * k * np.sin(t), np.full(n, 0.0009)]
        p.add(np.vstack([ring(1.45), ring(1.05)]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "carpet", np.repeat([(*tint[:3], 0), (*dim(tint, 0.72)[:3], 0)], n, 0))
        p.poly(ring(1.05), "carpet", dim(tint, 0.5))


def living(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    answers(a)
    drift(p)
    blown_in(a)
    moss = MOSS
    # Her place, by the window: what is left is its shape. The chair, the round table with the lamp
    disc(p, (-3.52, 1.50, 0.0007), 0.215, "carpet", dim(moss, 1.24), 28)
    p.poly([(x, y, 0.0006) for x, y in blob(-3.38, 0.90, 0.36, 4, 26, 0.96)], "carpet", dim(moss, 1.2))
    dents(p, [(-3.65, 0.66), (-3.09, 0.62), (-3.63, 1.17), (-3.10, 1.16)], moss)
    dents(p, [(-3.52, 1.50)], moss, 0.03)
    # His stands beside it still. Tonight somebody sat in it for a minute: the sheet is thrown back over its shoulder
    with at(p, (-3.42, 2.28, 0), 78):
        since = len(p.faces)
        sofa(p, np.random.default_rng(3), "rust", 1, 0.92, "square", 0, 8)
        chair = range(since, len(p.faces))
        inv = np.linalg.inv(p.frames[-1])
        v = np.vstack(p.verts) @ inv[:3, :3].T + inv[:3, 3]
        used = sorted({i for k in chair for i in p.faces[k]})
        new = {k: i for i, k in enumerate(used)}
        copy = lambda m: m.add(v[used], [tuple(new[i] for i in p.faces[k]) for k in chair], "paint")
        covered(p, copy, (1.9, 1.5), 1.02, "band", at_=(0.07, 0.62), turn=6, cell=0.075, seed=4, mm=2.6, seconds=2.2, back=True, wall=0.50, gap=0.024)
        a.solid_box(-0.46, -0.44, 0.46, 0.45, 0.9)
    # The sofa on the back wall
    with at(p, (-2.02, 3.045, 0)):
        shape = (((-1.0, -0.43, 0.02), (1.0, 0.42, 0.44), 0.05), ((-1.0, 0.16, 0.02), (1.0, 0.44, 0.85), 0.09), ((-1.0, -0.42, 0.02), (-0.78, 0.42, 0.62), 0.09), ((0.78, -0.42, 0.02), (1.0, 0.42, 0.62), 0.09))
        stands(p, shape, "cloth_plain", srgb("#4a2c20", "cloth_plain"), 0.05)
        covered(p, hidden(shape), (3.60, 2.36), 0.96, "white", at_=(0.02, 0.0), cell=0.08, seed=7, mm=0.7, most=11000, back=True, rub=0.7, stiff=0.12, seconds=1.7,
                spread=on_a_sofa(2.0, (0.16, 0.44), 0.2, 0.44, 0.43), wall=0.485)
        a.solid_box(-1.02, -0.45, 1.02, 0.46, 0.9)
    # The television, pulled out from the wall for its plug, and left there: in the light that falls out of the kitchen, and to be seen from the step: its broad side to both
    with at(p, (-1.13, 1.82, 0), 222):
        shape = (((-0.36, -0.22, 0.02), (0.36, 0.22, 0.74), 0.03),)
        stands(p, shape, "oak", dim(OAK, 0.7), 0.035)
        covered(p, hidden(shape), (1.62, 1.46), 0.86, "rose", turn=0, cell=0.066, seed=2, mm=1.0, most=5000, seconds=1.5, wall=0.325, spread=round_a_box(0.38, 0.24, 0.77))
        a.solid_box(-0.37, -0.23, 0.37, 0.23, 0.8)
    # A lamp on a long foot, a pillow case over its shade; the flex wound up and tied to the pole
    with at(p, (-3.62, 3.18, 0)):
        brass = srgb("#85754a", "chrome")
        p.lathe([(0.135, 0), (0.135, 0.008), (0.12, 0.018), (0.035, 0.03), (0.016, 0.05), (0.0105, 0.08)], "chrome", 24, tint=brass)
        p.tube([(0, 0, 0.07), (0, 0, 1.20)], 0.0105, "chrome", 12, brass, caps=False)
        shade = lambda m: (m.lathe([(0.0, 1.16), (0.205, 1.17), (0.21, 1.19), (0.13, 1.43), (0.0, 1.45)], "paint", 24), None)[1]
        covered(p, shade, (0.92, 0.92), 1.48, "ticking", at_=(0.02, -0.01), turn=24, cell=0.046, seed=9, floor=None, back=True, seconds=1.6, tidy=False)
        p.tube([(0.016 * math.cos(t), 0.016 * math.sin(t) - 0.001, 0.52 + 0.0052 * t / (2 * math.pi)) for t in np.linspace(0, 9 * 2 * math.pi, 9 * 10)], 0.0028, "plastic", 5, srgb("#3a2c20", "plastic"), caps=False)
        a.solid_circle((0, 0), 0.13, 1.5)
    with at(p, (-1.72, 0.40, 0.0), 1.5):
        rolled_rug(p, 1.95)
    with on(p, "E", 0.95, 2.95, 1.60):
        wall_clock(p)
    with on(p, "S", -0.62, Y0, 1.52), at(p, (0, 0, 0)):  # beside the door, at the height of her eyes
        cards.card(p, 0.125, 0.145, cards.moon, 1.5)
    woven(p, first)


# --- Kitchen
def her_cup(p: Mesh, r: float = 0.041, h: float = 0.064, n: int = 32, wet: bool = True) -> None:
    """White, thin, a sprig of five blue petals on it: the cup on the cards. Mouth down; its middle at the origin, its rim on z 0."""
    out = [(0.41, h + 0.0045), (0.44, h + 0.0045), (0.5, h), (0.62, h * 0.965), (0.8, h * 0.84), (0.93, h * 0.62), (0.985, h * 0.36), (1.0, h * 0.12), (1.012, 0.002), (0.99, 0.0)]
    p.lathe([(q * r, z) for q, z in out[::-1]], "glaze", n, tint=CHINA)
    p.lathe([(0.41 * r, h + 0.0045), (0.38 * r, h - 0.0005), (0.0004, h - 0.0005)], "glaze", n, tint=CHINA)  # its foot, a pool as thin as breath in it
    if wet:
        p.lathe([(0.36 * r, h + 0.0006), (0.0004, h + 0.0009)], "ice", 24, tint=(0.6, 0.6, 0.6, 0))
    p.tube(bend([(r * 0.93, 0, h * 0.72), (r * 1.3, 0, h * 0.76), (r * 1.52, 0, h * 0.52), (r * 1.36, 0, h * 0.27), (r * 0.985, 0, h * 0.24)], 4), [0.0036, *[0.0029] * 15, 0.0036], "glaze", 10, CHINA, caps=False)
    blue, green, gold = srgb("#2f5f93", "glaze"), srgb("#4a7450", "glaze"), srgb("#a98a40", "glaze")
    at_wall = lambda t, z: np.array([(np.interp(z / h, [q[1] / h for q in out[::-1]], [q[0] for q in out[::-1]]) * r + 0.0004) * f(t) for f in (math.cos, math.sin)] + [z])
    for turn in (-1.25, 1.95):  # inside out: the flower hangs head down now
        c = 0.47 * h
        for i in range(5):
            q = i * 2 * math.pi / 5 - math.pi / 2
            m = (turn + 0.17 * math.cos(q), c + 0.0062 * math.sin(q))
            p.poly([at_wall(m[0] + 0.115 * math.cos(s), m[1] + 0.0046 * math.sin(s)) for s in np.arange(10) * math.pi / 5], "glaze", blue)
        p.poly([at_wall(turn + 0.07 * math.cos(s), c + 0.0028 * math.sin(s)) * (1.012, 1.012, 1) for s in np.arange(8) * math.pi / 4], "glaze", gold)
        for g in (-1, 1):
            p.poly([at_wall(turn + g * x, c + z) for x, z in ((0.0, 0.010), (0.16, 0.0145), (0.34, 0.021), (0.17, 0.0205))][::g], "glaze", green)


def drainer(a: Asset) -> None:
    """A board of white enamel with grooves that run to the sink, the cup on it, a cloth folded beside it, damp, its saucer on edge against the wall's strip. Everything else in this room is dry."""
    p, w, d, white = a.near, 0.215, 0.20, srgb("#cfccc0", "enamel")
    o = lambda g, z: raise_(oblong(-w + g, -d + g, w - g, d - g, 0.022 - g * 0.5, 4), z)
    loops(p, [o(0.004, 0.001), o(0, 0.007), o(0.003, 0.0125), o(0.009, 0.012), o(0.016, 0.0065)], "enamel", white, cap=True)
    for i in range(9):
        y = -d + 0.045 + (2 * d - 0.09) * i / 8
        p.tube([(-w + 0.03, y, 0.0068), (w - 0.03, y, 0.0068)], 0.0032, "enamel", 6, white)
    # The cloth, a blue line along its edge; darker where the cup stands on it
    linen = srgb("#c9c5b4", "cloth_plain")
    with at(p, (0.115, -0.055, 0.0104), 6):
        for i in range(4):
            puff(p, (-0.072 + 0.002 * i, -0.112 + 0.003 * i, 0.0036 * i), (0.072 - 0.001 * i, 0.112 - 0.002 * i, 0.0036 * i + 0.0042), 0.0019, "cloth_plain", dim(linen, 1 - 0.03 * i), 0.0)
        for x in (-0.052, -0.044, -0.036):
            level(p, x - 0.0014, -0.102, x + 0.0014, 0.105, 0.01545, "cloth_plain", srgb("#4a6f9a", "cloth_plain"))
        since = len(p.verts)
        p.poly([(x, y, 0.0156) for x, y in blob(0.022, 0.03, 0.036, 8, 22, 1.2)], "cloth_plain", dim(linen, 0.76))
        answering(a, "damp", since, "goes", "garage", 0.0001)
    with at(p, (-0.075, -0.035, 0.0101), 38):
        her_cup(p)
        since = len(p.verts)
        p.poly([(x, y, -0.0006) for x, y in blob(0.004, -0.006, 0.054, 5, 26, 1.1)], "glaze", srgb("#aeb0aa", "glaze"))  # what ran down it
        answering(a, "ran_down", since, "goes", "garage", 0.0001)
        for i in range(6):
            t = i * 1.05 + 0.3
            bead(p, 0.0172 * math.cos(t), 0.0172 * math.sin(t), 0.0682, 0.0013 + 0.0005 * (i % 2), 0.7)
    with at(p, (-0.03, 0.135, 0.0098), 0), at(p, pitch=72), at(p, (0, 0.066, 0)):  # the saucer
        p.lathe([(0.026, 0), (0.027, 0.0025), (0.046, 0.006), (0.064, 0.013), (0.0665, 0.0145), (0.064, 0.0155), (0.045, 0.0088), (0.024, 0.0062), (0.022, 0.0045), (0.0004, 0.0045)], "glaze", 32, tint=CHINA)
        p.lathe([(0.026, 0), (0.0004, 0.0)][::-1], "glaze", 32, tint=CHINA)
        t = np.linspace(0, 2 * math.pi, 33)
        p.tube(np.c_[0.0605 * np.cos(t), 0.0605 * np.sin(t), np.full(33, 0.0143)], 0.0008, "glaze", 4, srgb("#2f5f93", "glaze"), caps=False)
    for x, y, r in ((-0.15, -0.09, 0.004), (-0.135, 0.02, 0.0028), (-0.02, -0.10, 0.0034), (-0.16, 0.055, 0.0022), (0.0, 0.055, 0.003), (-0.09, -0.125, 0.0026)):
        since = len(p.verts)
        bead(p, x, y, 0.0068, r)
        answering(a, f"drop_{round(1000 * (x - 7 * y))}", since, "goes", "garage", 0.0001)


def tea_tin(p: Mesh) -> None:
    dye = srgb("#3f5a4a", "metal")
    soft(p, (-0.042, -0.034, 0), (0.042, 0.034, 0.10), 0.005, "metal", dye, "t")
    soft(p, (-0.0435, -0.0355, 0.10), (0.0435, 0.0355, 0.121), 0.005, "metal", dim(dye, 1.15), "b")
    with at(p, (0, -0.0345, 0.052)):
        hang(p, "wares", "tea", 0.07, 0.054)


def dinette(p: Mesh) -> None:
    """A top of grey laminate in a band of ribbed steel, on four bent tubes. Dust, and in it what tonight left: where a sleeve lay, a round from the cup."""
    w, d, h, t = 0.34, 0.34, 0.75, 0.032
    top = (*srgb("#a39d92", "linoleum")[:3], 0.2)
    o = lambda g, z: raise_(oblong(-w + g, -d + g, w - g, d - g, 0.05 - g * 0.6, 5), z)
    loops(p, [o(0.002, h - t), o(-0.002, h - t + 0.004), o(0.001, h - t + 0.011), o(-0.002, h - t + 0.018), o(0.001, h - 0.007), o(0.0, h - 0.001), o(0.004, h)], "chrome", (0.45, 0.45, 0.44, 0.15))
    p.poly(o(0.004, h), "linoleum", top)
    p.poly([(x, y, h - t) for x, y, _ in o(0.004, 0)[::-1]], "oak", (0.3, 0.3, 0.3, 0))
    clean = dim(srgb("#a39d92", "linoleum"), 0.74)
    p.poly([(x, y, h + 0.0004) for x, y in blob(-0.01, 0.215, 0.098, 4, 26, 1.45)], "linoleum", clean)
    q = np.linspace(0, 2 * math.pi, 25)
    v = np.vstack([np.c_[0.06 + k * np.cos(q), 0.0 + k * np.sin(q), np.full(25, h + 0.0008)] for k in (0.0205, 0.0185)])
    p.add(v, [(i, i + 1, 26 + i, 25 + i) for i in range(24)], "glaze", srgb("#6f675a", "glaze"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.tube(bend([(sx * (w - 0.10), sy * (d - 0.10), h - t - 0.012), (sx * (w - 0.055), sy * (d - 0.055), h - t - 0.03), (sx * (w - 0.04), sy * (d - 0.04), h - t - 0.09), (sx * (w - 0.015), sy * (d - 0.015), 0.012)], 3), 0.0125, "chrome", 12, (0.45, 0.45, 0.44, 0.1))
            p.lathe([(0.0155, 0), (0.016, 0.01), (0.0145, 0.024)], "rubber", 12, (sx * (w - 0.015), sy * (d - 0.015), 0))
    for s in (-1, 1):
        p.box((-w + 0.1, s * (d - 0.1) - 0.008, h - t - 0.03), (w - 0.1, s * (d - 0.1) + 0.008, h - t), "metal", srgb("#8a8880", "metal"), skip="t")


def dinette_chair(p: Mesh) -> None:
    """One bent tube, a seat and a back of red oilcloth with a pale piping; faces -y."""
    red, pale = srgb("#7e3a32", "plastic"), srgb("#cfc6ae", "plastic")
    tube = (0.45, 0.45, 0.44, 0.1)
    for s in (-1, 1):
        p.tube(bend([(s * 0.185, -0.17, 0.012), (s * 0.175, -0.165, 0.25), (s * 0.168, -0.15, 0.40), (s * 0.165, -0.10, 0.432), (s * 0.165, 0.08, 0.436), (s * 0.168, 0.17, 0.47), (s * 0.168, 0.205, 0.60), (s * 0.162, 0.235, 0.80), (s * 0.13, 0.243, 0.845), (0, 0.246, 0.852)], 3), 0.0115, "chrome", 12, tube, caps=False)
        p.tube(bend([(s * 0.165, 0.06, 0.434), (s * 0.172, 0.13, 0.38), (s * 0.19, 0.20, 0.012)], 4), 0.0115, "chrome", 12, tube, caps=False)
        for y in (-0.17, 0.20):
            p.lathe([(0.0145, 0), (0.015, 0.008), (0.0135, 0.022)], "rubber", 12, (s * (0.185 if y < 0 else 0.19), y, 0))
    puff(p, (-0.205, -0.21, 0.442), (0.205, 0.20, 0.492), 0.024, "plastic", red, 0.009, 4, piped=("ft", "lt", "rt", "kt"), pipe=pale)
    with at(p, (0, 0.226, 0.70), pitch=-7):
        puff(p, (-0.18, -0.030, -0.105), (0.18, 0.006, 0.115), 0.016, "plastic", red, 0.006, 3, piped=("ft", "fb", "fl", "fr"), pipe=pale)


def calendar(p: Mesh) -> None:
    """November of last year. Every day crossed through as it was over, up to the twenty-sixth; the next has a ring round it, and after that nobody turned the page."""
    paper, inkish = srgb("#cdc8b6", "paper"), srgb("#38342e", "paper")
    w, h = 0.29, 0.44
    for i in range(3):
        quad(p, -w / 2, -h + 0.002 * i, w / 2, 0, "paper", dim(paper, 0.9 + 0.05 * i), -0.0012 - 0.0008 * i)
    with at(p, (0, -0.0034, -0.098)):
        hang(p, "prints", "autumn", 0.27, 0.172)
    p.box((-w / 2, -0.0052, -0.007), (w / 2, 0, 0.004), "metal", srgb("#8f8c82", "metal"), skip="k")
    t = np.linspace(0, 2 * math.pi, 13)
    p.tube(np.c_[0.007 * np.cos(t), np.full(13, -0.003), 0.010 + 0.007 * np.sin(t)], 0.001, "metal", 5, srgb("#8f8c82", "metal"), caps=False)
    write(p, "NOVEMBER", 0, -0.212, 0.0145, inkish, -0.0034, 0.16, middle=True)
    red, pencil = srgb("#a02c22", "paper"), srgb("#5a5650", "paper")
    cw, ch, x0, z0 = 0.0385, 0.0375, -0.1348, -0.226
    for i in range(8):
        quad(p, x0 + cw * i - 0.0003, z0 - ch * 5, x0 + cw * i + 0.0003, z0, "paper", dim(inkish, 1.8), -0.0033)
    for j in range(6):
        quad(p, x0, z0 - ch * j - 0.0003, x0 + cw * 7, z0 - ch * j + 0.0003, "paper", dim(inkish, 1.8), -0.00335)
    rng = np.random.default_rng(5)
    for n in range(1, 31):
        k = n + 1  # it began on a Wednesday
        i, j = (k + 1) % 7, (k + 1) // 7
        x, z = x0 + cw * i, z0 - ch * j
        write(p, str(n), x + 0.003, z - 0.0115, 0.0085, red if i == 0 else inkish, -0.0036, 0.14)
        if n <= 26:
            a, b = (float(rng.uniform(-0.002, 0.002)) for _ in range(2))
            for u0, v0, u1, v1 in ((0.012, 0.030 + a, 0.033 + b, 0.012), (0.013 + a, 0.011, 0.033, 0.031 + b)):
                q0, q1 = np.array([x + u0, z - v0]), np.array([x + u1, z - v1])
                m = np.array([-(q1 - q0)[1], (q1 - q0)[0]])
                m = m / np.linalg.norm(m) * 0.0006
                c = [q0 - m, q1 - m, q1 + m, q0 + m]
                if np.cross(c[1] - c[0], c[2] - c[0]) < 0:
                    c = c[::-1]
                p.poly([(e[0], -0.0039, e[1]) for e in c], "paper", pencil)
        elif n == 27:
            s = np.linspace(0, 2.15 * math.pi, 26)
            p.tube(np.c_[x + 0.0155 + 0.0165 * np.cos(s + 1) * (1 + 0.02 * s), np.full(26, -0.0040), z - 0.0165 + 0.0145 * np.sin(s + 1) * (1 + 0.02 * s)], 0.0007, "paper", 4, srgb("#2f5f93", "paper"), caps=False)


def kitchen(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with on(p, "S", 0, Y0):  # x runs to the west here
        with at(p, (-3.48, -0.33, HIGH)):
            drainer(a)
        bead(p, -2.75, -0.285, HIGH - 0.1755, 0.004)
        with at(p, (-2.75, -0.2375, HIGH + 0.1365), pitch=180):  # one hangs at the tap
            p.lathe([(0.0042, 0), (0.0044, 0.003), (0.0032, 0.0068), (0.0002, 0.0088)], "ice", 12, tint=(0.62, 0.62, 0.62, 0))
        # The brush in its jar, dry for a year
        with at(p, (-2.20, -0.12, HIGH)):
            p.lathe([(0.034, 0.003), (0.036, 0.006), (0.037, 0.03), (0.037, 0.088), (0.0385, 0.0915), (0.036, 0.092), (0.034, 0.03)], "glaze", 22, tint=srgb("#8a8d80", "glaze"))
            with at(p, (0.004, 0, 0.012), 30, pitch=-9):
                p.tube([(0, 0, 0), (0, 0, 0.19)], [0.0055, 0.0068], "wood_raw", 10, srgb("#a08a66", "wood_raw"))
                p.lathe([(0.014, 0.185), (0.021, 0.20), (0.021, 0.222), (0.012, 0.232), (0.0004, 0.234)], "wood_raw", 14, tint=srgb("#a08a66", "wood_raw"))
                p.lathe([(0.0225, 0.196), (0.029, 0.208), (0.0225, 0.221)], "cloth_plain", 18, tint=srgb("#a99e7c", "cloth_plain"))
    # The cards: on every door what is behind it, on the stove what it is not for any more
    with on(p, "N", 0, 3.55):
        with at(p, (AJAR[0], -0.31, 0), -AJAR[2]), at(p, ((AJAR[1] - AJAR[0]) / 2, -0.0195, EYE + 0.47)):
            cards.card(p, 0.125, 0.145, lambda b: cards.cup(b, 8), 1.2, glows=1.0)
        # This one's tape has dried out in a year. It comes off while one is in the shop, and lies on the worktop under it; where it was the door has kept its colour
        with at(p, (2.965, -0.31 - 0.0195, EYE + 0.47)):
            quad(p, -0.0615, -0.0715, 0.0615, 0.0715, "trim", srgb("#dcd6c2", "trim"), -0.0004)
            since = len(p.verts)
            with at(p, (0, -0.0010, 0)):
                cards.card(p, 0.125, 0.145, cards.plate, -0.8)
            answering(a, "card_up", since, "goes", "garage")
        since = len(p.verts)
        with at(p, (2.93, -0.325, HIGH + 0.0010), 27), at(p, pitch=-90):
            cards.card(p, 0.125, 0.145, cards.plate, 0, held="")
        answering(a, "card_down", since, "comes", "garage")
        # Her cups, five of six; where the sixth stood the shelf paper is clean
        paper = srgb("#c9c2a6", "paper")
        level(p, 2.402, -0.296, 2.752, -0.014, EYE + 0.0186, "paper", paper)
        for i in range(6):
            with at(p, (2.462 + 0.115 * (i % 3), -0.225 + 0.115 * (i // 3), EYE + 0.0192), (28, 0, 100, 60, 15, 80)[i]):
                if i == 1:
                    disc(p, (0, 0, 0.0002), 0.042, "paper", dim(paper, 1.25), 26)
                else:
                    her_cup(p, n=20, wet=False)
        for i in range(4):  # saucers, stacked, on the shelf over them
            p.lathe([(0.026, 0), (0.046, 0.006), (0.066, 0.0145), (0.045, 0.0088), (0.0004, 0.0045)], "glaze", 26, (2.50, -0.15, EYE + 0.351 + 0.0062 * i), CHINA)
        with at(p, (2.57, -0.61 + 0.0105, 0.42)):
            cards.card(p, 0.125, 0.145, cards.pan, -1.0, glows=0.7)
    with on(p, "E", EAST, 0):
        for x, what, lean in ((-1.215, cards.glass, 0.9), (-0.805, cards.bowl, -1.1)):
            with at(p, (x, -0.31 - 0.0195, EYE + 0.47)):
                cards.card(p, 0.125, 0.145, what, lean, glows=0.9)
        with at(p, (-1.02, -0.61 + 0.0105, 0.777)):
            cards.card(p, 0.125, 0.088, cards.spoon, 0, 0.72, held="tack", glows=0.8)
        with at(p, (-1.81, -0.6605, 0.50)):
            cards.card(p, 0.125, 0.145, cards.flame, 0.6)
        with at(p, (-1.625, -0.19, HIGH + 0.0315), 158):
            kettle(p)
        with at(p, (-1.27, -0.15, HIGH + 0.0005), 9):
            tea_tin(p)
    # A towel over the top of the refrigerator's door
    with on(p, "E", EAST, 0), at(p, (-2.98, -0.02, 0)), at(p, (-0.358, -0.606, 0), -34), at(p, (0.40, -0.035, 1.5305 - 0.0455)):
        stripe = srgb("#a8483a", "cloth_plain")
        over_rail(p, 0.30, 0.30, 0.22, 0.046, "cloth_plain", lambda i, j: stripe if j in (1, 2, 17, 18) else srgb("#c9c3b0", "cloth_plain"), 9, 20, 3, 0.015, 0.006, 1.06)
    with on(p, "E", EAST, 0), at(p, (-2.98, -0.02, 0)), at(p, (-0.358, -0.606, 0), -34), at(p, (0.17, -0.0822, 1.30)):
        cards.card(p, 0.125, 0.145, cards.milk, 1.0, glows=0.8)
    with at(p, (1.44, 0.60, 0), 0):
        dinette(p)
        a.solid_box(-0.33, -0.33, 0.33, 0.33, 0.76)
        with at(p, (-0.05, -0.09, 0.7505 + 0.4925 + 0.009), 176), at(p, pitch=180):  # one chair is up on it, legs in the air
            dinette_chair(p)
    with at(p, (1.52, 1.16, 0), -14):  # the other is not
        dinette_chair(p)
        a.solid_box(-0.17, -0.16, 0.17, 0.2, 0.86)
    with on(p, "W", 1.05, 0.66, 1.83):
        calendar(p)
    tape(a)
    # Soles in the dust: in from the living room, to the stove, the sink, the chair, and out toward the hall
    block = lambda x, y: x < 1.12 or y < 0.92 or (abs(x - 1.5) < 0.28 and y < 1.45)
    walked(p, [(1.0, 1.95), (2.1, 1.75), (3.3, 1.72), (3.52, 1.78)], DUST_LINO, "linoleum", 0.6, True, block)
    walked(p, [(3.4, 1.45), (3.0, 1.0), (2.75, 0.95)], DUST_LINO, "linoleum", 0.42, True, block)
    walked(p, [(2.5, 1.1), (1.95, 1.5), (1.6, 1.62)], DUST_LINO, "linoleum", 0.5, False, block)
    walked(p, [(1.75, 1.8), (1.72, 2.5), (1.68, 3.5)], DUST_LINO, "linoleum", 0.6, True, block)
    woven(p, first)


# --- Back room
def pot(p: Mesh, r: float, h: float, tint: Tint = CLAY, dish: bool = True) -> None:
    """Fired clay with a white bloom of lime, soil shrunk away from its wall. Its middle at the origin."""
    z = 0.012 if dish else 0.0
    if dish:
        p.lathe([(r * 0.8, 0), (r * 1.08, 0.004), (r * 1.14, 0.022), (r * 1.09, 0.023), (r * 1.03, 0.009), (0.0005, 0.008)], "concrete", 22, tint=dim(tint, 0.92))
    n = 23
    prof = [(r * 0.70, z), (r * 0.94, z + h * 0.74), (r * 1.06, z + h * 0.75), (r * 1.1, z + h * 0.77), (r * 1.1, z + h * 0.985), (r * 1.06, z + h), (r * 0.98, z + h * 0.99), (r * 0.94, z + h * 0.88)]
    lime = np.array([0.75, 1.1, 1.0, 1.05, 1.0, 1.12, 0.9, 0.7])
    p.lathe(prof, "concrete", n - 1, tint=np.array([(*(min(1.0, c * k * (1 + 0.05 * math.sin(i * 1.3 + j))) for c in tint[:3]), 0.0) for j, k in enumerate(lime) for i in range(n)]))
    p.poly([(x, y, z + h * 0.88) for x, y in blob(0, 0, r * 0.93, round(r * 1000), 18, 1.0)], "carpet", srgb("#4a3c30", "carpet"))


BROWN = ("#8a6a42", "#7a5836", "#9a7f52", "#6e5138", "#a08a5c")


def dried(p: Mesh, kind: str, r: float, z: float, seed: int, k: float = 1.0) -> None:
    """What stood in a pot and got no more water. fern, rubber, vine, blades, shrub, cactus. z: the soil."""
    rng = np.random.default_rng(seed)
    dye = lambda i: srgb(BROWN[(seed + i) % 5], "paper")
    if kind == "fern":
        for i in range(17):
            a, long, up = i * 137.5 + float(rng.uniform(-12, 12)), k * float(rng.uniform(0.20, 0.33)), float(rng.uniform(0.75, 1.25))
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            t = np.linspace(0, 1, 8)
            out, high = long * (t - 0.18 * t**3) * math.cos(up * 0.72), long * (1.15 * math.sin(up) * t - (1.35 + 0.4 * math.sin(i)) * t**2.2)
            q = np.c_[r * 0.25 * c + out * c, r * 0.25 * s + out * s, z + high]
            p.tube(q, np.linspace(0.0015, 0.0006, 8), "paper", 4, dim(dye(i), 0.7), caps=False)
            side = np.array([-s, c, 0])
            for j in range(1, 8):
                w = 0.034 * k * math.sin(math.pi * (j + 0.6) / 8.4) ** 0.8
                for g in (-1, 1):
                    b = q[j] if j < 8 else q[-1]
                    along = (q[min(j + 1, 7)] - q[j - 1]) * 0.42
                    v = np.array([b, b + side * g * w * 0.55 + along * 0.55 - (0, 0, 0.004), b + side * g * w + along * 0.5 - (0, 0, 0.012 + 0.006 * (i % 3)), b + side * g * w * 0.5 + along * 0.05 - (0, 0, 0.006)])
                    f = (0, 1, 2, 3) if g < 0 else (3, 2, 1, 0)
                    p.add(v, [f], "paper", dye(i + j // 4))
                    p.add(v - (0, 0, 0.0004), [f[::-1]], "paper", dim(dye(i), 0.75))
    elif kind == "rubber":
        top = 0.42 * k
        stem = bend([(0, 0, z), (0.012, 0.004, z + top * 0.4), (0.002, -0.006, z + top * 0.75), (0.02, 0.0, z + top)], 3)
        p.tube(stem, np.linspace(0.0085, 0.004, len(stem)), "bark_maple", 9, PLAIN)
        for i in range(8):
            b = stem[2 + i % (len(stem) - 2)]
            dry_leaf(p, b, i * 137.5, k * float(rng.uniform(0.12, 0.17)), 0.062 * k, 2.1, dye(i), seed * 9 + i, 0.35)
    elif kind == "blades":
        for i in range(20):
            t, a = np.linspace(0, 1, 7), i * 137.5
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            long, bow = k * float(rng.uniform(0.26, 0.42)), float(rng.uniform(1.6, 3.2))
            ang = 1.45 - bow * t**1.3
            out, high = np.r_[0, np.cumsum(np.cos(ang[:-1]) * long / 6)], np.r_[0, np.cumsum(np.sin(ang[:-1]) * long / 6)]
            high = np.maximum(high, -z + 0.012) if z < 0.5 else high
            w = 0.0085 * k * np.sin(np.pi * np.clip(0.2 + 0.8 * t, 0, 1)) ** 0.6 + 0.0006
            m = np.c_[r * 0.3 * c + out * c, r * 0.3 * s + out * s, z + high]
            e = np.outer(w, (-s, c, 0))
            v = np.vstack([m - e, m + (0, 0, -0.003), m + e])
            f = [(j + 7 * g, j + 1 + 7 * g, j + 8 + 7 * g, j + 7 + 7 * g) for j in range(6) for g in (0, 1)]
            p.add(v, f, "paper", dye(i), smooth=True)
            p.add(v - (0, 0, 0.0005), [q[::-1] for q in f], "paper", dim(dye(i), 0.75), smooth=True)
    elif kind == "vine":
        for i in range(6):
            a = -90 + (i - 2.5) * 34
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            fall_ = k * float(rng.uniform(0.18, 0.46))
            q = bend([(r * 0.3 * c, r * 0.3 * s, z), (r * 0.9 * c, r * 0.9 * s, z + 0.045), (r * 1.32 * c, r * 1.32 * s, z + 0.005), (r * 1.45 * c + 0.01, r * 1.45 * s, z - fall_ * 0.5), (r * 1.4 * c + 0.02 * math.sin(i), r * 1.42 * s, z - fall_)], 4)
            p.tube(q, 0.0013, "bark_maple", 5, PLAIN, caps=False)
            for j in range(3, len(q), 2):
                dry_leaf(p, q[j], a + (70 if j % 4 == 1 else -70), 0.034 * k, 0.026 * k, 1.9, dye(i + j), seed + i * 20 + j, -0.2, 3)
    elif kind == "shrub":
        for i in range(5):
            a = i * 72 + 20
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            h = k * float(rng.uniform(0.2, 0.34))
            q = bend([(0.012 * c, 0.012 * s, z), (0.05 * c, 0.05 * s, z + h * 0.45), (0.075 * c + 0.01 * s, 0.075 * s, z + h)], 4)
            p.tube(q, np.linspace(0.0055, 0.0024, len(q)), "bark_maple", 7, PLAIN)
            for j in (4, 6, 8):
                w = q[j] + (0.03 * math.cos(j * 2 + i), 0.03 * math.sin(j * 2 + i), 0.028)
                p.tube([q[j], w], [0.002, 0.0012], "bark_maple", 5, PLAIN)
                if (i + j) % 3:
                    with at(p, tuple(w - (0, 0, 0.012))):
                        crumple(p, 0.015 * k, dye(i + j), seed + i * 5 + j)
    elif kind == "cactus":
        for x, y, h, lean, w in ((0, 0, 0.23, 9, 0.036), (0.042, 0.012, 0.10, 24, 0.022)):
            with at(p, (x, y, z - 0.004), 40, roll=lean):
                n = 16
                t = np.arange(n) / n * 2 * math.pi
                fold = 1 + 0.16 * np.cos(8 * t)
                rows = [np.c_[w * k * e * fold * np.cos(t), w * k * e * fold * np.sin(t), np.full(n, h * k * q)] for q, e in ((0, 0.7), (0.12, 0.62), (0.3, 0.9), (0.55, 0.72), (0.75, 0.95), (0.92, 0.7), (1.0, 0.18))]
                loops(p, rows, "cloth_plain", srgb("#8d8458", "cloth_plain"), cap=True)


def pail(p: Mesh, r: float, h: float) -> None:
    """White enamel with a blue rim, chipped once; dry inside, a line where the water stood."""
    white, blue = srgb("#cbc9bf", "enamel"), srgb("#3a5578", "enamel")
    p.lathe([(r * 0.72, 0.0), (r * 0.76, 0.003), (r * 0.985, h - 0.008)], "enamel", 28, tint=white)
    p.lathe([(r * 0.985, h - 0.009), (r * 1.02, h - 0.006), (r * 1.025, h), (r * 0.995, h + 0.003), (r * 0.96, h - 0.004)], "enamel", 28, tint=blue)
    p.lathe([(r * 0.96, h - 0.004), (r * 0.90, h * 0.66), (r * 0.895, h * 0.65), (r * 0.72, 0.012), (0.0005, 0.010)], "enamel", 28, tint=np.repeat([(*white[:3], 0), (*white[:3], 0), (*dim(white, 0.8)[:3], 0), (*dim(white, 0.86)[:3], 0), (*dim(white, 0.84)[:3], 0)], 29, 0))
    t = np.linspace(0.12, math.pi - 0.12, 15)
    p.tube(np.c_[r * 1.06 * np.cos(t), r * 0.9 * np.sin(t) * 0.94, h - 0.02 + r * 0.42 * np.sin(t)], 0.0024, "metal", 6, srgb("#8a8880", "metal"), caps=False)
    for s in (-1, 1):
        ball(p, (s * r * 1.03, 0.02, h - 0.02), 0.009, "enamel", blue, 10, 6)


def stool(p: Mesh, h: float) -> None:
    """Three legs, a round seat, painted green once."""
    green = srgb("#5f7462", "paint")
    p.lathe([(0.0005, h - 0.03), (0.13, h - 0.03), (0.142, h - 0.024), (0.146, h - 0.012), (0.142, h - 0.002), (0.13, h), (0.0005, h)], "paint", 26, tint=green)
    for i in range(3):
        a = i * 2 * math.pi / 3 + 0.4
        c, s = math.cos(a), math.sin(a)
        p.tube([(0.155 * c, 0.155 * s, 0), (0.15 * c, 0.15 * s, 0.02), (0.085 * c, 0.085 * s, h - 0.028)], [0.0115, 0.0135, 0.0125], "paint", 10, green)
        b = a + 2 * math.pi / 3
        k = 0.128
        p.tube([(k * c, k * s, h * 0.33), (k * math.cos(b), k * math.sin(b), h * 0.33)], 0.007, "paint", 8, green, caps=False)


TIERS = ((6.63, 0.26), (6.82, 0.50), (7.01, 0.74))
"""The steps he built for her pots: where each board's middle lies along y, and how high."""


def plants(a: Asset) -> None:
    """Three steps of boards before the window and everything she could not take with her. He hung a pail over them and led a wick of cotton into every pot: that keeps for three weeks."""
    p, x0, x1 = a.near, 2.92, 4.12
    raw = PINE
    for y, z in TIERS:
        soft(p, (x0, y - 0.088, z - 0.02), (x1, y + 0.088, z), 0.003, "oak", raw)
    for x in (x0 + 0.05, x1 - 0.05):
        for (y, z), foot in zip(TIERS, (0.0, 0.0, 0.0), strict=True):
            p.box((x - 0.018, y + 0.045, foot), (x + 0.018, y + 0.08, z - 0.02), "oak", dim(raw, 0.92), skip="tb")
        v = np.array([(x + s * 0.011, y, z) for s in (1, -1) for y, z in ((6.54, 0.10), (6.60, 0.06), (7.09, 0.68), (7.03, 0.72))])
        p.add(v, [(0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0), (0, 1, 2, 3), (7, 6, 5, 4)], "oak", dim(raw, 0.86))
    a.solid_box(x0, 6.54, x1, Y1, 0.8)
    grown = (  # x, tier, radius, height, what, seed, how large
        (3.06, 0, 0.066, 0.12, "shrub", 3, 0.72), (3.32, 0, 0.058, 0.105, "cactus", 5, 1.0), (3.62, 0, 0.078, 0.135, "fern", 1, 0.66), (3.95, 0, 0.062, 0.11, "blades", 8, 0.62),
        (3.14, 1, 0.074, 0.13, "blades", 2, 0.95), (3.50, 1, 0.055, 0.10, "vine", 4, 0.8), (3.84, 1, 0.072, 0.13, "shrub", 7, 1.05),
        (3.10, 2, 0.07, 0.125, "vine", 6, 0.9), (3.98, 2, 0.085, 0.15, "rubber", 9, 1.0),
    )
    where = []
    for x, tier, r, h, kind, seed, k in grown:
        y, z = TIERS[tier]
        with at(p, (x, y, z), seed * 40):
            pot(p, r, h, dim(CLAY, 0.9 + 0.05 * (seed % 4)))
        with at(p, (x, y, z)):
            dried(p, kind, r, 0.012 + h * 0.88, seed, k)
            a_ = -70 + 25 * math.sin(seed * 3)  # a label pushed into the soil, and on it, small, how it looked in flower
            with at(p, (r * 0.62 * math.cos(math.radians(a_)), r * 0.62 * math.sin(math.radians(a_)), 0.012 + h * 0.86), a_ + 90, pitch=-7):
                p.box((-0.0035, 0, -0.01), (0.0035, 0.0012, 0.026), "plastic", srgb("#cfcbbd", "plastic"), skip="b")
                with at(p, (0, 0, 0.041)):
                    cards.card(p, 0.029, 0.034, lambda b, s=seed: cards.in_flower(b, s), 0, 0.25, held="")
        where.append((x, y, z + 0.012 + h * 0.88, r, h))
    # The pail stands on a stool on the top board's left, higher than all of them
    sx, sy, top = 2.66, 6.90, 0.80
    with at(p, (sx, sy, 0), 15):
        stool(p, top)
    with at(p, (sx, sy, top), 25):
        pail(p, 0.115, 0.17)
    a.solid_circle((sx, sy), 0.15, 0.97)
    wick = srgb("#c9c0a2", "cloth_plain")
    rim = np.array([sx, sy, top + 0.1765])
    for i, (x, y, z, r, h) in enumerate(where):
        d = np.array([x - sx, y - sy])
        d /= np.linalg.norm(d)
        t = math.atan2(d[1], d[0]) + 0.10 * (i - 4) * 0.8
        e = np.array([math.cos(t), math.sin(t)])
        lip = rim + (*(e * 0.1155), 0)
        inside = rim + (*(e * 0.095), -0.15)
        over = np.array([x - d[0] * r * 1.04, y - d[1] * r * 1.04, z + h * 0.125 + 0.004])
        mid = (lip + over) / 2
        sag = min(0.10, 0.12 * float(np.linalg.norm(lip - over)) + 0.02)
        cable(p, [inside, lip - (*(e * 0.013), 0.03), lip + (0, 0, 0.001), lip + (*(e * 0.02), -0.022), (mid[0], mid[1], max(mid[2] - sag, over[2] + 0.015)), over + (*(-d * 0.012), 0.006), over + (*(d * 0.02), -0.006), (x - d[0] * r * 0.4, y - d[1] * r * 0.4, z + 0.002)], 0.0024, wick, 5, 3, "cloth_plain")
    # On the sill of the window one more, and what fell
    s = HOLES["w_back"].z0 + 0.003
    with at(p, (3.62, 7.255, s)):
        pot(p, 0.05, 0.085, srgb("#7d8a86", "glaze"), False)
        dried(p, "blades", 0.05, 0.085 * 0.88, 11, 0.62)
    rng = np.random.default_rng(21)
    for i in range(34):
        on_floor = i > 9
        x = float(rng.uniform(2.97, 4.06))
        if on_floor:
            y, z = float(rng.uniform(6.12, 6.56)), 0.0065
        else:
            y, z = [(q + 0.06, w + 0.0065) for q, w in TIERS][i % 3]
        dry_leaf(p, (x, y, z), float(rng.uniform(0, 360)), float(rng.uniform(0.02, 0.055)), 0.022, 0.25, srgb(BROWN[i % 5], "paper"), i, 0.12, 3)


def telephone(p: Mesh) -> None:
    """Black, a dial, its hook at the side; the receiver on it, the cord coiled. Turned toward the room."""
    body = srgb("#1a1918", "plastic")
    prof = lambda g, y: np.array([(q[0], y, q[1]) for q in oblong(-0.075 + g, -0.11 + g, 0.075 - g, 0.10 - g, 0.024, 4)])
    loops(p, [prof(0, 0), prof(0, -0.035), prof(0.006, -0.05), prof(0.018, -0.058)], "plastic", body, cap=True)
    with at(p, (0.0, -0.058, -0.028), pitch=90):
        p.lathe([(0.047, 0), (0.047, 0.004), (0.043, 0.006)], "chrome", 30, tint=(0.4, 0.4, 0.4, 0.1))
        p.lathe([(0.043, 0.0045), (0.018, 0.0055), (0.0005, 0.0055)], "plastic", 30, tint=srgb("#c4bda6", "plastic"))
        p.lathe([(0.0175, 0.006), (0.0165, 0.0095), (0.0005, 0.010)], "paper", 20, tint=srgb("#c9c3ae", "paper"))
        # The plate with its ten holes: rings round what is pale under it
        for i in range(10):
            q = math.radians(62 + i * 29)
            t = np.linspace(0, 2 * math.pi, 13)
            c = (0.031 * math.cos(q), 0.031 * math.sin(q))
            p.tube(np.c_[c[0] + 0.0066 * np.cos(t), c[1] + 0.0066 * np.sin(t), np.full(13, 0.0085)], 0.0016, "chrome", 5, (0.42, 0.42, 0.42, 0.1), caps=False)
        t = np.linspace(0, 2 * math.pi, 31)
        p.tube(np.c_[0.0405 * np.cos(t), 0.0405 * np.sin(t), np.full(31, 0.0078)], 0.0018, "chrome", 6, (0.42, 0.42, 0.42, 0.1), caps=False)
    for x in (-0.047, 0.047):  # the cradle on top
        p.tube(bend([(x, -0.03, 0.095), (x, -0.034, 0.112), (x, -0.052, 0.117), (x, -0.064, 0.128)], 3), 0.0045, "chrome", 8)
        p.tube(bend([(x, -0.03, 0.105), (x, -0.015, 0.117), (x, -0.004, 0.13)], 3), 0.0045, "chrome", 8)
    way = [(-0.092, -0.037, 0.128), (-0.075, -0.037, 0.142), (-0.045, -0.037, 0.150), (0.0, -0.037, 0.153), (0.045, -0.037, 0.150), (0.075, -0.037, 0.142), (0.092, -0.037, 0.128)]
    p.tube(bend(way, 3), [0.012, 0.015, 0.0145, *[0.0118] * 13, 0.0145, 0.015, 0.012], "plastic", 14, body)
    for s in (-1, 1):
        with at(p, (s * 0.088, -0.037, 0.128), roll=s * 12), at(p, pitch=180):
            p.lathe([(0.016, -0.008), (0.026, 0.004), (0.0285, 0.012), (0.026, 0.0165), (0.0005, 0.0175)], "plastic", 20, tint=body)
    line = coil(20, 0.0065, [(-0.086, -0.03, 0.095), (-0.115, -0.028, 0.0), (-0.128, -0.024, -0.17), (-0.07, -0.022, -0.225), (-0.02, -0.024, -0.112)], 8)
    p.tube(line, 0.0021, "plastic", 5, body, caps=False)


def back(a: Asset) -> None:
    p = a.near
    with at(p, (1.5, 7.355, 0.0013), 180, scale=(-1, 0.62, 0.42)):  # and here: he came in from the greenhouse with both hands full, an hour ago
        drift(p, 0.033, 24000)
    first = len(p.faces)
    # The table with its four chairs, all under one cloth
    with at(p, (2.72, 5.52, 0), 3):
        shape = [((-0.52, -0.40, 0.30), (0.52, 0.40, 0.752), 0.02), *(((s * 0.56 - 0.14, -0.21, 0.42), (s * 0.56 + 0.14, 0.21, 0.835), 0.03) for s in (-1, 1)), *(((-0.21 + 0.03 * s, s * 0.44 - 0.14, 0.42), (0.21 + 0.03 * s, s * 0.44 + 0.14, 0.835), 0.03) for s in (-1, 1)),
                        ((-0.60, -0.18, 0.40), (0.60, 0.18, 0.46), 0.02), ((-0.18, -0.50, 0.40), (0.18, 0.50, 0.46), 0.02)]
        stands(p, shape[:1], "oak", dim(OAK, 0.6), 0.05)
        covered(p, hidden(shape), (2.56, 2.30), 1.02, "cream", turn=0, cell=0.066, seed=12, mm=1.0, most=8000, seconds=1.5, spread=round_a_box(0.70, 0.58, 0.87))
        a.solid_box(-0.68, -0.56, 0.68, 0.56, 0.93)
    with at(p, (0.80, 6.25, 0), 90):  # a sideboard against the wall, and the sheet's edge along the wall with it: what hung behind showed as a black line round the whole
        shape = (((-0.62, -0.21, 0.02), (0.62, 0.215, 0.88), 0.012),)
        stands(p, shape, "oak", dim(OAK, 0.8), 0.04)
        start = round_a_box(0.64, 0.23, 0.91)
        covered(p, hidden(shape), (2.44, 1.20), 1.16, "green", at_=(-0.03, -0.37), turn=0, cell=0.067, seed=15, mm=1.0, most=5000, back=True, seconds=1.5, wall=0.248, spread=start, held=0.63)
        a.solid_box(-0.63, -0.24, 0.63, 0.23, 0.9)
    plants(a)
    with on(p, "W", 0.55, 5.24, 1.36):
        telephone(p)
        for i, (what, lean) in enumerate(((cards.house, 0.8), (cards.doctor, -1.0), (cards.flower, 0.4))):  # whom one can ring, and what number that is: one stroke, two, three
            with at(p, (0.0, 0, -0.32 - 0.105 * i)):
                cards.card(p, 0.088, 0.098, what, lean, 0.62)
                for j in range(i + 1):
                    quad(p, 0.056 + 0.013 * j, -0.022, 0.062 + 0.013 * j, 0.022, "paint", cards.BLACK, -0.0006)
    with on(p, "N", 2.26, Y1), at(p, (0.0, -0.095, 0), pitch=-3.2):  # a broom, on its head as it should not be
        p.tube([(0, 0, 0.17), (0, 0, 1.32)], 0.0115, "wood_raw", 12, srgb("#a0865a", "wood_raw"))
        soft(p, (-0.13, -0.022, 0.12), (0.13, 0.022, 0.165), 0.008, "wood_raw", srgb("#8f3a2c", "wood_raw"))
        n = 27
        for y, g in ((-0.018, 1), (0.018, -1)):
            u = np.linspace(-1, 1, n)
            v = np.vstack([np.c_[u * 0.142, np.full(n, y * 1.5) + 0.003 * np.sin(u * 40), 0.004 + 0.004 * np.abs(np.sin(u * 23))], np.c_[u * 0.126, np.full(n, y), np.full(n, 0.122)]])
            f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
            p.add(v, f if g > 0 else [q[::-1] for q in f], "cloth_plain", srgb("#a08a58", "cloth_plain"))
    walked(p, [(1.70, 3.75), (1.5, 4.15), (0.75, 4.2)], DUST_OAK, "oak", 0.6)
    woven(p, first)


__all__ = ["OAK", "PINE", "STEAM", "back", "ink", "kitchen", "living", "walked", "woven"]
