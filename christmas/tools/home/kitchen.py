"""The kitchen and the corner where they eat. World axes of the plan, floor at 0. On the table lies what came with the thing the visitor holds in the hand."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from drape import fall, shapes
from forms import (
    age,
    bend,
    bent,
    cling,
    dyed,
    hung,
    let_fall,
    loops,
    mark,
    oblong,
    raise_,
    since,
    soft,
    sweep,
)
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import ball_of_paper, bracket, unseen, woven
from prints import SNAPS, WARES, covered, framed, hang
from rooms import disc_front
from small import (
    LETTERS,
    aimed,
    blob,
    cable,
    coil,
    flatly,
    flex,
    ink,
    loft,
    pad,
    plugged,
    smoothed,
    spill,
)
from things import (
    at,
    ball,
    dim,
    disc,
    glow,
    level,
    patch,
    puff,
    quad,
    slab,
)
from walls import BRASS_C, on
from wear import gown, uniform

OAK: Tint = (0.46, 0.4, 0.34, 0)
PINE: Tint = (0.44, 0.35, 0.27, 0)
"""Cupboards; and what is of paler wood and has been waxed more often."""
TOP = srgb("#b3a183", "plastic")
GOLD = srgb("#b8862c", "enamel")
ALMOND = srgb("#d0c5a8", "enamel")
WHITE: Tint = (0.52, 0.52, 0.51, 0)
"""Of enamel, a little yellowed."""
ENAMEL: Tint = (0.62, 0.61, 0.58, 0)
STEEL: Tint = (0.62, 0.62, 0.64, 0)
BLACK = srgb("#17171a", "plastic")
VINYL = srgb("#7c2622", "plastic")
CHECK, CLOTH = srgb("#a83a34", "curtain"), (0.52, 0.5, 0.45, 0)
FLOUR: Tint = (0.62, 0.6, 0.56, 0)
BACK, RIGHT, LEFT = 7.42, 3.72, -1.80
"""The kitchen's walls."""
FACE, SIDE, HIGH = BACK - 0.62, RIGHT - 0.62, 0.9
"""Front edge of the counter along the back wall and along the right one, and its height."""
SOFFIT, WALLS, UNDER = 2.12, 0.33, 1.42
STOVE = (5.76, 6.52)
TX, TY, TZ = 2.60, 1.75, 0.75
"""Middle of the table and its height: far enough from the window for the chair there to be drawn out."""


# --- Pens, crayons, paper
def stroke(p: Mesh, line: np.ndarray, wide: float, tint: Tint, y: float = 0.0, seed: int = 0, uneven: float = 0.22, mat: str = "paper", tone: float = 0.0) -> None:
    """One line drawn by hand on an upright sheet at y: it swells and thins, and starts and ends where the hand set down and lifted. tone: how unevenly the wax covers."""
    q = np.asarray(line, float)
    if len(q) > 2:  # at a sharp corner the hand starts anew, or the line would pinch
        s = np.diff(q, axis=0)
        s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
        for i in range(1, len(q) - 1):
            if s[i - 1] @ s[i] < 0.3:
                stroke(p, q[: i + 1], wide, tint, y, seed, uneven, mat, tone)
                stroke(p, q[i:], wide, tint, y - 0.00005, seed + 1, uneven, mat, tone)
                return
    d = np.gradient(q, axis=0) if len(q) > 2 else np.tile(q[-1] - q[0], (len(q), 1))
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    q = q.copy()
    q[0] -= d[0] * wide * 0.4
    q[-1] += d[-1] * wide * 0.4
    k = np.arange(len(q))
    w = wide / 2 * (1 + uneven * np.sin(k * 2.1 + seed * 1.7) + uneven * 0.6 * np.sin(k * 4.3 + seed * 0.9))
    w[[0, -1]] *= 0.72
    n = np.c_[-d[:, 1], d[:, 0]] * w[:, None]
    a, b = q - n, q + n
    v = np.vstack([np.c_[a[:, 0], np.full(len(q), y), a[:, 1]], np.c_[b[:, 0], np.full(len(q), y), b[:, 1]]])
    m = len(q)
    t = np.array([dim(tint, 1 + tone * math.sin(i * 1.9 + seed * 2.7)) for i in range(m)] * 2) if tone else tint
    p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], mat, t)


def write(p: Mesh, text: str, x: float, z: float, tall: float, tint: Tint, y: float = -0.001, pen: float = 0.11, wob: float = 0.0, rng: np.random.Generator | None = None, mat: str = "paper", middle: bool = False) -> float:
    """small.write with a pen that is not a ruler: the round letters are round, lines lean, thicken and overrun. Same arguments. Each stroke lies a hair before the last: two in one plane bake black."""
    k, own = tall / 6, np.random.default_rng(sum(map(ord, text)))
    rng = rng or own
    step, shaky = 5.6 * k, 0.12 + wob
    if middle:
        x -= sum(step * (0.62 if c in "I' .!1" else 1) for c in text.upper()) / 2 - 0.8 * k
    many = 0
    for ch in text.upper():
        dz, lean = wob * tall * float(rng.uniform(-1, 1)), wob * float(rng.uniform(-0.6, 0.6))
        for line in LETTERS.get(ch, ()):
            q = np.array([(a + b * lean, b) for a, b in line]) + own.uniform(-1, 1, (len(line), 2)) * 0.9 * shaky
            stem = 1 if ch in "BDPR" and len(q) > 3 else 0  # it is a straight line down, then the bows
            if len(q) > 3 and ch in "BCDGOPRSUJ023568*9" and tall > 0.012:
                q = np.vstack([q[:stem], bend(q[stem:], 2)])
            many += 1
            stroke(p, np.c_[x + q[:, 0] * k, z + q[:, 1] * k + dz], pen * tall, tint, y - 0.00016 * (many % 5), many, 0.16, mat)
        x += step * (0.62 if ch in "I' .!1" else 1)
    return x


def page(p: Mesh, w: float, h: float, tint: Tint = PLAIN, curls: Sequence[tuple[int, int, float]] = (), nu: int = 4, nv: int = 4, off: float = 0.0012, fade: float = 0.06, shows: str = "", belly: float = 0.0, cast: Callable[[np.ndarray], np.ndarray] | None = None) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A sheet against something upright at y 0, its middle at the origin. curls: which corner (sx, sz) stands off, and how far; belly: how far its foot does, since it is held at its head only. shows: one of prints.PRINTS or
    prints.WARES that covers it. cast(points in the plan): the colour of what is behind, and the sheet throws its soft shadow there, down and away from the stove's lamp: 7 mm of light map to a texel cannot.
    Gives fn(x, z), how far its face is from the wall, for `bent`."""
    def lift(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        s = off + belly * np.clip(0.5 - np.asarray(z) / h, 0, 1) ** 1.6 + 0.0 * np.asarray(x)
        for sx, sz, much in curls:
            s = s + much * np.clip(((x * sx / (w / 2) + z * sz / (h / 2)) / 2 - 0.25) / 0.75, 0, 1.1) ** 2
        return s
    front = lambda u, v: np.c_[(u - 0.5) * w, -lift((u - 0.5) * w, (v - 0.5) * h), (v - 0.5) * h]
    if cast:
        o = np.array([(-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1)]) * (w / 2, h / 2)
        way, soft_ = np.array([-0.45, -0.8]) * (0.006 + 0.5 * belly), 0.007 + 0.5 * belly
        q = np.vstack([o * 0.86, o * (1 - 0.004 / np.array([w, h])) + way * 0.7, o * (1 + 2 * soft_ / np.array([w, h])) + way])
        q = np.c_[q[:, 0], np.zeros(len(q)), q[:, 1]]
        m = p.frames[-1]
        n = len(o)
        hue = cast(q @ m[:3, :3].T + m[:3, 3]) * np.repeat((0.5, 0.6, 1.0), n)[:, None]
        p.add(q, [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for j in range(2) for i in range(n)], "enamel", np.c_[hue, np.zeros(len(q))])
    start = mark(p)
    if shows:
        covered(p, "wares" if shows in WARES else "snaps" if shows in SNAPS else "prints", shows, w, h, front, nu, nv, tint)
    else:
        p.grid(front, nu, nv, "paper", tint)
    age(p, start, lambda x, y, z: 1 - fade * (np.abs(x / w) + np.abs(z / h)) ** 2)
    if curls:
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        q, n = front(u.ravel(), v.ravel()), nu + 1
        cell = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(nv) for i in range(nu)]
        p.add(q + (0, 0.0005, 0), [f for f in cell if q[list(f), 1].min() < -off - belly - 0.001], "paper", dim((0.96, 0.93, 0.84, 0) if shows else tint, 0.8))  # its other side, where one can see it

    def face(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The sheet as it is, folded from flat pieces, whichever way each is cut in two: a line drawn on the smooth curve would sink into it."""
        a, b = np.clip((x / w + 0.5) * nu, 0, nu - 1e-6), np.clip((z / h + 0.5) * nv, 0, nv - 1e-6)
        i, j = np.floor(a), np.floor(b)
        a, b = a - i, b - j
        at_ = lambda di, dj: lift(((i + di) / nu - 0.5) * w, ((j + dj) / nv - 0.5) * h)
        p0, p1, q0, q1 = at_(0, 0), at_(1, 0), at_(0, 1), at_(1, 1)
        one = np.where(a >= b, p0 + a * (p1 - p0) + b * (q1 - p1), p0 + b * (q0 - p0) + a * (q1 - q0))
        two = np.where(a + b <= 1, p0 + a * (p1 - p0) + b * (q0 - p0), q1 + (1 - a) * (q0 - q1) + (1 - b) * (p1 - q1))
        return np.maximum(one, two)

    return face


def lines(p: Mesh, x0: float, x1: float, z: float, n: int, step: float, hue: str = "#8a867c", y: float = -0.0008, thick: float = 0.0022) -> None:
    """Print too small to read."""
    for i in range(n):
        quad(p, x0, z - step * i, x1 - (x1 - x0) * (0.38 if i == n - 1 else 0.06 * (i * 5 % 3)), z - step * i + thick, "paper", ink(hue), y)


def magnet(p: Mesh, x: float, y: float, z: float, hue: str, r: float = 0.0105) -> None:
    """A round one with a rolled edge, flat on the sheet it holds."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(r, 0), (r * 0.96, 0.004), (r * 0.6, 0.0064), (0.0004, 0.0068)], "plastic", 11, tint=srgb(hue, "plastic"))


def gingham(p: Mesh, x0: float, x1: float, z0: float, z1: float, full: float = 1.6, cell: float = 0.042, fold: float = 0.13, deep: float = 0.024, seed: int = 0, both: bool = False) -> None:
    """Red and white check on a rod at z1, sewn by her mother: drape.curtain with a colour for each cell. both: people pass behind it, and the check is woven, not printed. y 0 is the rod's plane, the room toward -y."""
    span = x1 - x0
    nu, nv, folds = round(span * full / cell), max(4, round((z1 - z0) / cell)), max(2, round(span / fold))
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    rng = np.random.default_rng(seed)
    even = np.interp(u[0], np.linspace(0, 1, folds + 1), np.r_[0, np.sort(np.linspace(0, 1, folds + 1)[1:-1] + rng.normal(0, 0.14 / folds, folds - 1)), 1])
    wave = np.sin(np.broadcast_to(even, u.shape) * folds * 2 * math.pi + seed)
    q = np.stack([x0 + span * np.broadcast_to(even, u.shape), -deep * wave * (1.25 - 0.55 * v), z0 + (z1 - z0) * v], -1)
    rest = np.stack([u * span * full, v * (z1 - z0)], -1)
    x = fall(q, rest, v > 1 - 1e-6, wall=0.04, seconds=1.3, stiff=0.1, rounds=10, seed=seed)
    pale = tuple((a + b) / 2 for a, b in zip(CLOTH, CHECK))
    hue = lambda i, j: CHECK if j == 0 or (i % 2 and j % 2) else pale if i % 2 or j % 2 else CLOTH
    dyed(p, x, rest, "curtain", hue, None if both else pale)
    if both:
        a_, b_ = np.gradient(x, axis=1), np.gradient(x, axis=0)
        way = np.cross(a_, b_)
        way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
        dyed(p, (x - way * 0.003)[:, ::-1], rest[:, ::-1], "curtain", lambda i, j: hue(nu - 1 - i, j), off=0.005)  # from the street nobody comes nearer than three metres


# --- The kitchen, large
def pull(p: Mesh, x: float, z: float, y: float, upright: bool = False) -> None:
    """A bow of brass on two rosettes, gone brown where no finger reaches."""
    t = dim(BRASS_C, 0.9)
    with at(p, (x, y, z), roll=90 if upright else 0):
        p.tube(bend([(-0.041, -0.001, 0), (-0.036, -0.017, 0), (-0.02, -0.0245, 0), (0.02, -0.0245, 0), (0.036, -0.017, 0), (0.041, -0.001, 0)], 2)[[0, 1, 2, 4, 6, 8, 9, 10]], [0.0058, 0.0046, 0.0042, 0.0046, 0.0046, 0.0042, 0.0046, 0.0058], "chrome", 5, t, caps=False)
        for s in (-1, 1):
            with at(p, (s * 0.041, 0, 0), pitch=90):
                p.lathe([(0.0085, 0), (0.0055, 0.0028)], "chrome", 9, tint=dim(t, 0.8))


def board(p: Mesh, points: Sequence[Sequence[float]], tint: Tint, level_: bool = False, seed: int = 0, mat: str = "oak") -> None:
    """One flat piece of a door: its grain runs up it, or along it if it lies between two others, and is no neighbour's."""
    p.poly(points, mat, tint)
    p.uvs[-1] = (p.uvs[-1][:, ::-1] if level_ else p.uvs[-1]) + (seed * 0.137 % 0.9, seed * 0.311 % 0.9)


def raised(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, tint: Tint, arch: float = 0.0, side: int = 1, ajar: float = 0.0, seed: int = 0) -> None:
    """A cupboard door on a front at y: two stiles, two rails, and between them a panel raised by the plane. arch: how high the upper rail is hollowed out. side: where its pull sits, -1 left, 1 right; ajar: degrees it stands open."""
    hinge, t, m = (x0 if side > 0 else x1), 0.019, 0.05
    with at(p, (hinge, y, 0), -ajar * side):
        x0, x1 = x0 - hinge, x1 - hinge
        e = 0.0035
        a, b, c, d = x0 + m, x1 - m, z0 + m, z1 - m
        first = mark(p)
        box = [np.array([(x0 + g, yy, z0 + g), (x1 - g, yy, z0 + g), (x1 - g, yy, z1 - g), (x0 + g, yy, z1 - g)]) for g, yy in ((0, 0), (0, -t + e), (e, -t))]
        loops(p, box, "oak", dim(tint, 0.94), smooth=False)

        def field(g: float, yy: float) -> np.ndarray:
            low = [(a + g, yy, c + g), (b - g, yy, c + g)]
            if not arch:
                return np.array([*low, (b - g, yy, d - g), (a + g, yy, d - g)])
            half = (b - a) / 2 - g
            u = np.linspace(1, -1, 9)
            return np.array(low + [((a + b) / 2 + s * half, yy, d - g - arch * (1 - (0.5 + 0.5 * math.cos(math.pi * min(1.0, abs(s) * 1.18))) ** 0.8)) for s in u])

        o = field(0, -t)
        k = 2
        for i, (q0, q1) in enumerate(((x0 + e, a), (b, x1 - e))):
            board(p, [(q0, -t, z0 + e), (q1, -t, z0 + e), (q1, -t, z1 - e), (q0, -t, z1 - e)], dim(tint, (1.0, 1.04)[i]), False, seed + i)
        board(p, [(a, -t, z0 + e), (b, -t, z0 + e), (b, -t, c), (a, -t, c)], dim(tint, 1.03), True, seed + 2)
        board(p, [*o[k:][::-1], (b, -t, z1 - e), (a, -t, z1 - e)], dim(tint, 0.98), True, seed + 3)
        # A shallow cove, a flat, a long slope up to the field. The light comes from above and from the stove: what faces that way is paler, what turns from it a shade darker, nothing more.
        rings = [o, field(0.011, -t + 0.0046), field(0.017, -t + 0.0052), field(0.047, -t + 0.0006)]
        n = len(o)
        for r0, r1, up, down, near, off_ in zip(rings, rings[1:], (1.13, 0.94, 0.86), (0.82, 0.92, 1.12), (1.05, 0.95, 0.94), (0.92, 0.95, 1.04)):
            patch(p, np.vstack([r0, r1]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "oak", [dim(tint, up if i == 0 else off_ if i == 1 else near if i == n - 1 else down) for i in range(n)], smooth=False)
        board(p, rings[-1], dim(tint, 1.05), False, seed + 5)
        x, z = (x1 - 0.026 if side > 0 else x0 + 0.026), (z0 + 0.1 if z0 > 1 else z1 - 0.1)
        age(p, first, lambda x_, y_, z_: 1 - 0.16 * np.exp(-((x_ - x) ** 2 + (z_ - z) ** 2) / 0.012))  # hands
        pull(p, x, z, -t, True)
        if ajar:  # its back
            p.poly([(x0, 0, z0), (x0, 0, z1), (x1, 0, z1), (x1, 0, z0)], "oak", dim(tint, 0.8))
    for z in (z0 + 0.06, z1 - 0.095):  # two hinges, their barrels in the gap beside it
        p.tube([(hinge - 0.002 * side, y - 0.0185, z), (hinge - 0.002 * side, y - 0.0185, z + 0.035)], 0.0032, "chrome", 4, dim(BRASS_C, 0.8), caps=False)


def filled(p: Mesh, x0: float, z0: float, x1: float, z1: float, a: float, c: float, b: float, d: float, y: float) -> None:
    """The face frame where it shows, between a door (a, c to b, d) and the edge of its bay: brought forward to 7 mm behind the doors' faces. Left at their backs no light came into the gap, and it was a black bar."""
    t, f = dim(OAK, 0.82), y - 0.012
    for u0, v0, u1, v1 in ((x0, z0, a, z1), (b, z0, x1, z1), (a, z0, b, c), (a, d, b, z1)):
        if u1 - u0 > 1e-4 and v1 - v0 > 1e-4:
            quad(p, u0, v0, u1, v1, "oak", t, f)


def run(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float, doors: int, knob: int = 0, arch: float = 0.0, open_: int = -1) -> None:
    """Cupboard doors side by side on a front at y. knob: side of the first one's pull, the next has it opposite. open_: which one nobody has pushed shut."""
    for i in range(doors):
        a, b = x0 + (x1 - x0) * i / doors, x0 + (x1 - x0) * (i + 1) / doors
        side = knob or (1 if i % 2 == 0 else -1)
        seed = i * 7 + round(x0 * 9) + round(z0 * 5)
        g = 0.002
        filled(p, a, z0, b, z1, a + g, z0 + g, b - g, z1 - g, y)
        raised(p, a + g, z0 + g, b - g, z1 - g, y, dim(OAK, 0.96 + 0.045 * (seed % 3)), arch, side, 7.5 if i == open_ else 0.25 * (seed % 3), seed)


def drawer(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float) -> None:
    a, b, c, d, t, e = x0 + 0.002, x1 - 0.002, z0 + 0.002, z1 - 0.002, 0.019, 0.007
    filled(p, x0, z0, x1, z1, a, c, b, d, y)
    tint = dim(OAK, 1.0 + 0.03 * (round(z0 * 31) % 3))
    loops(p, [np.array([(a + g, y - w, c + g), (b - g, y - w, c + g), (b - g, y - w, d - g), (a + g, y - w, d - g)]) for g, w in ((0, 0), (0, t - 0.005), (e, t))], "oak", dim(tint, 0.97))
    board(p, [(a + e, y - t, c + e), (b - e, y - t, c + e), (b - e, y - t, d - e), (a + e, y - t, d - e)], tint, True, round(z0 * 40 + x0 * 9))
    pull(p, (x0 + x1) / 2, (z0 + z1) / 2, y - t)


def frame(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float, hole: tuple[float, float] | None = None) -> None:
    """The front of a cupboard behind its doors. hole: from where to where along it one can look in."""
    t = dim(OAK, 0.9)
    if not hole:
        quad(p, x0, z0, x1, z1, "oak", t, y)
        return
    a, b = hole
    for u0, v0, u1, v1 in ((x0, z0, a, z1), (b, z0, x1, z1), (a, z0, b, z0 + 0.03), (a, z1 - 0.03, b, z1)):
        quad(p, u0, v0, u1, v1, "oak", t, y)


def shelf_inside(p: Mesh, a: float, b: float, z0: float, z1: float, y: float, deep: float) -> None:
    """What the door that stands ajar lets one see: glasses upside down on a shelf, cups."""
    inn, z0, z1 = dim(OAK, 0.55), z0 + 0.03, z1 - 0.03
    c = y + deep
    for q in ([(a, c, z0), (b, c, z0), (b, c, z1), (a, c, z1)], [(a, y, z0), (a, c, z0), (a, c, z1), (a, y, z1)], [(b, c, z0), (b, y, z0), (b, y, z1), (b, c, z1)], [(a, y, z0), (b, y, z0), (b, c, z0), (a, c, z0)], [(a, c, z1), (b, c, z1), (b, y, z1), (a, y, z1)]):
        p.poly(q, "oak", inn)
    m = (z0 + z1) / 2 + 0.02
    p.box((a, y + 0.03, m), (b, c, m + 0.016), "oak", dim(OAK, 0.8), skip="klr")
    for i, (hue, k) in enumerate((("#8a3a2c", 1.0), ("#c8b890", 1.0))):
        x, zz = b - 0.075 - 0.105 * i, z0
        p.lathe([(0.03 * k, 0), (0.039 * k, 0.012), (0.039 * k, 0.088), (0.034 * k, 0.088)], "glaze", 16, (x, y + 0.075, zz), srgb(hue, "glaze"))


def tiles(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, ref: float) -> None:
    """Four and a quarter inches, set by himself on a weekend in 1978: counted from ref and from the counter up."""
    k = 0.15 / 0.108
    q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    p.poly([(x, y, z) for x, z in q], "tile", (0.53, 0.5, 0.44, 0), np.array([((x - ref) * k, (z - HIGH) * k) for x, z in q]))


def decal(p: Mesh, i: int, j: int, y: float, ref: float, hue: str, seed: int) -> None:
    """On some of the tiles a flower was burnt in, with a stalk."""
    x, z = ref + (i + 0.5) * 0.108, HIGH + (j + 0.5) * 0.108
    leaf, dye = srgb("#6a7038", "glaze"), srgb(hue, "glaze")
    p.poly([(x - 0.0012, y, z - 0.04), (x + 0.0012, y, z - 0.04), (x + 0.001, y, z), (x - 0.001, y, z)], "glaze", leaf)
    for s in (-1, 1):
        p.poly([(x, y - 0.0001, z - 0.03), (x + s * 0.018, y - 0.0001, z - 0.02), (x + s * 0.022, y - 0.0001, z - 0.01), (x + s * 0.006, y - 0.0001, z - 0.017)][::s], "glaze", leaf)
    for n in range(6):
        t = n * math.pi / 3 + 0.2 * seed
        c, s = math.cos(t), math.sin(t)
        p.poly([(x + c * r - s * w, y - 0.0002 - 0.00005 * (n % 3), z + 0.012 + s * r + c * w) for r, w in ((0.003, 0), (0.014, -0.006), (0.0205, 0), (0.014, 0.006))], "glaze", dye)
    disc_front(p, x, y - 0.0005, z + 0.012, 0.005, srgb("#6a3418", "glaze"), 6, "glaze")


def counter_top(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """Laminate, the colour of oatmeal; rubbed pale where one stands, brown along the wall."""
    nx, ny = max(1, round((x1 - x0) / 0.19)), max(1, round((y1 - y0) / 0.15))
    x, y = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
    x, y = x.ravel(), y.ravel()
    k = 1 + 0.03 * np.sin(x * 23 + 2 * np.sin(y * 17)) + 0.025 * np.sin(y * 31 + x * 9)
    for cx, cy, r in ((1.7, FACE, 0.2), (2.72, FACE + 0.12, 0.2), (SIDE + 0.05, 5.6, 0.14)):
        k += 0.13 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r**2)
    k -= 0.16 * np.exp(-(((BACK - y) / 0.05) ** 2)) + 0.16 * np.exp(-(((RIGHT - x) / 0.05) ** 2))
    t = np.c_[np.outer(k, TOP[:3]) * [1, 0.99, 0.97], np.zeros(len(x))]
    n = nx + 1
    p.add(np.c_[x, y, np.full(len(x), HIGH)], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(ny) for i in range(nx)], "plastic", t)


def cupboards(a: Asset) -> None:
    p, y, x = a.near, FACE + 0.03, SIDE + 0.03
    left, toe = 0.85, 0.09
    foot: Tint = (0.09, 0.075, 0.06, 0)
    # Below, along the back: a door, the pair under the sink, drawers, a door into the corner
    frame(p, left, x, toe, HIGH - 0.04, y)
    quad(p, left, 0, x + 0.07, toe, "paint", foot, y + 0.07)
    p.poly([(left, y, toe), (left, y + 0.07, toe), (x, y + 0.07, toe), (x, y, toe)], "oak", dim(OAK, 0.4))
    p.poly([(left, BACK, 0), (left, y, 0), (left, y, HIGH - 0.04), (left, BACK, HIGH - 0.04)], "oak", dim(OAK, 0.8))
    run(p, left, 1.21, toe, 0.86, y, 1, 1)
    drawer(p, 1.21, 2.19, 0.71, 0.86, y)
    run(p, 1.21, 2.19, toe, 0.71, y, 2)
    for i, (z0, z1) in enumerate(((toe, 0.34), (0.34, 0.54), (0.54, 0.71), (0.71, 0.86))):
        drawer(p, 2.19, 2.66, z0, z1, y - (0.055 if i == 3 else 0))  # the one with the tea towels never shuts
    p.box((2.21, y - 0.055, 0.725), (2.64, y, 0.835), "oak", dim(OAK, 0.6), skip="fkt")
    level(p, 2.21, y - 0.055, 2.64, y, 0.8, "cloth_plain", srgb("#8a9a80", "cloth_plain"))
    with at(p, (2.33, y - 0.074, 0.857)):  # a corner of one hangs out
        p.grid(lambda u, v: np.c_[(u - 0.5) * 0.09 * (1.15 - 0.3 * v), np.interp(v, (0, 0.72, 0.86, 1), (-0.008, -0.004, 0.004, 0.05)) - 0.004 * np.sin(u * 7) * (1 - v), np.interp(v, (0, 0.72, 0.86, 1), (-0.085 + 0.0, 0.0, 0.004, -0.02)) - 0.02 * u * (1 - v)], 4, 5, "cloth_plain", srgb("#c8bfa4", "cloth_plain"))
    # A blind piece in the corner: past it each run opens clear of the other, and this one of the oven's bar
    drawer(p, 2.66, 2.965, 0.71, 0.86, y)
    run(p, 2.66, 2.965, toe, 0.71, y, 1, -1)
    # ...and along the garage's wall, the stove between
    with on(p, "E", RIGHT, 0):
        f = -0.59
        for y0, y1 in ((5.45, STOVE[0]), (STOVE[1], y)):
            u, v = -y1, -y0
            frame(p, u, v, toe, HIGH - 0.04, f)
            quad(p, u, 0, v, toe, "paint", foot, f + 0.07)
            p.poly([(u, f, toe), (u, f + 0.07, toe), (v, f + 0.07, toe), (v, f, toe)], "oak", dim(OAK, 0.4))
            u += 0.075 if y0 > 6 else 0
            drawer(p, u, v, 0.71, 0.86, f)
            run(p, u, v, toe, 0.71, f, 1, -1 if y0 < 6 else 1)
        for q, s in ((-5.45, 1), (-STOVE[0], -1), (-STOVE[1], 1)):
            p.poly([(q, f, 0), (q, 0, 0), (q, 0, HIGH - 0.04), (q, f, HIGH - 0.04)][::s], "oak", dim(OAK, 0.85))
    # The top, with a band of aluminium round its edge, ribbed, as they made them in 1965
    sx0, sx1, sy0, sy1 = 1.29, 2.11, FACE + 0.1, BACK - 0.12
    for q in ((left, FACE, sx0, BACK), (sx1, FACE, RIGHT, BACK), (sx0, FACE, sx1, sy0), (sx0, sy1, sx1, BACK), (SIDE, STOVE[1], RIGHT, FACE), (SIDE, 5.44, RIGHT, STOVE[0])):
        counter_top(p, *q)
    h = HIGH
    band = [(-0.006, h + 0.0004), (-0.004, h + 0.0016), (0.0, h + 0.0012), (0.0028, h - 0.0018), (0.0032, h - 0.009), (0.0008, h - 0.0125), (0.0032, h - 0.016), (0.0032, h - 0.024), (0.0008, h - 0.0275), (0.0032, h - 0.031), (0.002, h - 0.04), (-0.028, h - 0.041)]
    for way in ([(left, FACE), (SIDE, FACE), (SIDE, STOVE[1])], [(SIDE, STOVE[0]), (SIDE, 5.44), (RIGHT, 5.44)]):
        sweep(p, way, band, "metal", srgb("#a39d90", "metal"))
    # Tiles up to the cupboards, a few with a flower
    yy, ref = BACK - 0.004, 0.836
    for q in ((left, h, 1.15, UNDER), (2.25, h, RIGHT, UNDER), (1.15, h, 2.25, 1.052)):
        tiles(p, *q, yy, ref)
    for i, j, hue in ((1, 3, "#b8641e"), (14, 2, "#b8641e"), (18, 3, "#a8461c")):
        decal(p, i, j, yy - 0.0004, ref, hue, i)
    with on(p, "E", RIGHT, 0):
        ref = -BACK - 0.02
        for q in ((-BACK, h, -STOVE[1], UNDER), (-STOVE[1], h, -STOVE[0], 1.72), (-STOVE[0], h, -5.45, UNDER)):
            tiles(p, *q, -0.004, ref)
        for i, j, hue in ((3, 2, "#a8461c"), (11, 4, "#a8461c")):
            decal(p, i, j, -0.0044, ref, hue, i)
        soft(p, (-5.45, -0.008, h), (-5.439, 0, UNDER), 0.003, "glaze", srgb("#c8b896", "glaze"), "kbt")
    sink(p, sx0, sy0, sx1, sy1)
    # On the wall, and the soffit above them all
    d = BACK - WALLS
    p.box((0.06, d - 0.03, SOFFIT), (RIGHT, BACK, CEIL), "wallpaper", (0.5, 0.42, 0.27, 0), skip="tkr")
    p.box((RIGHT - WALLS - 0.03, 5.44, SOFFIT), (RIGHT, d - 0.03, CEIL), "wallpaper", (0.5, 0.42, 0.27, 0), skip="tkr")
    cove = [(0.0, SOFFIT + 0.03), (0.007, SOFFIT + 0.028), (0.01, SOFFIT + 0.018), (0.019, SOFFIT + 0.004), (0.019, SOFFIT - 0.004), (0.0, SOFFIT - 0.004)]
    sweep(p, [(0.06, d - 0.03), (RIGHT - WALLS - 0.03, d - 0.03), (RIGHT - WALLS - 0.03, 5.44)], cove, "oak", OAK)
    ajar = (2.335, RIGHT - WALLS)
    for x0, x1, z0, n, knob in ((0.06, 1.07, 1.78, 2, 0), (0.84, 1.07, UNDER, 1, -1), (*ajar, UNDER, 2, 0)):
        z1 = 1.78 if (x0, z0) == (0.84, UNDER) else SOFFIT
        looked = (x0, x1) == ajar
        p.box((x0, d, z0), (x1, BACK, z1), "oak", dim(OAK, 0.88), skip="tkf")
        if looked:
            hole = ((x0 + x1) / 2 + 0.02, x1 - 0.08)
            frame(p, x0, x1, z0, z1, d, hole)
            shelf_inside(p, *hole, z0, z1, d, 0.26)
        else:
            frame(p, x0, x1, z0, z1, d)
        run(p, x0, x1 - 0.045 * looked, z0, z1, d, n, knob, 0.045 if z1 - z0 > 0.4 else 0.022, 1 if looked else -1)
    with on(p, "E", RIGHT, 0):
        for y0, y1, z0, n, knob in ((5.45, STOVE[0], UNDER, 1, -1), (STOVE[0], STOVE[1], 1.72, 2, 0), (STOVE[1], d, UNDER, 1, 1)):
            p.box((-y1, -WALLS, z0), (-y0, 0, SOFFIT), "oak", dim(OAK, 0.88), skip="tkf")
            frame(p, -y1, -y0, z0, SOFFIT, -WALLS)
            run(p, -y1 + 0.045 * (y1 == d), -y0, z0, SOFFIT, -WALLS, n, knob, 0.045 if SOFFIT - z0 > 0.5 else 0.025)
    # Between the two over the sink, a board he sawed in waves
    n, x0, x1 = 18, 1.07, 2.335
    wave = [(x0 + (x1 - x0) * i / n, 2.035 - 0.022 * math.cos(i / n * 6 * math.pi) + 0.03 * abs(2 * i / n - 1) ** 3 * -1) for i in range(n + 1)]
    with at(p, (0, d + 0.01, 0)):
        k = len(p.faces)
        slab(p, [*wave, (x1, SOFFIT), (x0, SOFFIT)], 0.016, "oak", OAK, True)
        for i in range(k, len(p.faces)):
            p.uvs[i] = p.uvs[i][:, ::-1]
    a.solid_box(left, FACE, RIGHT, BACK)
    a.solid_box(SIDE, 5.44, RIGHT, FACE)


def sink(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """Cast iron, enamelled, two bowls, let into the top; tea has got into it. The tap over the middle."""
    rim, m, n = HIGH + 0.0095, (x0 + x1) / 2, 3
    first = mark(p)
    big = lambda g, r: oblong(x0 - 0.02 + g, y0 - 0.02 + g, x1 + 0.02 - g, y1 + 0.02 - g, r, n)
    loops(p, [raise_(big(0, 0.045), HIGH + 0.0002), raise_(big(-0.0008, 0.045), HIGH + 0.005), raise_(big(0.0035, 0.043), rim - 0.0012), raise_(big(0.011, 0.038), rim)], "enamel", WHITE)
    for s in (-1, 1):
        a, b = (x0 - 0.009, m) if s < 0 else (m, x1 + 0.009)
        out = oblong(a, y0 - 0.009, b, y1 + 0.009, (0, 0, 0.038, 0.038) if s < 0 else (0.038, 0.038, 0, 0), n)
        bx0, bx1, by0, by1 = (x0 + 0.03, m - 0.02, y0 + 0.02, y1 - 0.075) if s < 0 else (m + 0.02, x1 - 0.03, y0 + 0.02, y1 - 0.075)
        into = lambda g, z, r, bx0=bx0, bx1=bx1, by0=by0, by1=by1: raise_(oblong(bx0 + g, by0 + g, bx1 - g, by1 - g, r, n), z)
        loops(p, [raise_(out, rim), into(0, rim, 0.06)], "enamel", WHITE, smooth=False)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        q = into(0, 0, 0.06)[:, :2] - (cx, cy)
        drain = q / np.linalg.norm(q, axis=1, keepdims=True)
        loops(p, [into(0, rim, 0.06), into(0.008, rim - 0.004, 0.056), into(0.012, rim - 0.016, 0.056), into(0.019, HIGH - 0.14, 0.055), into(0.04, HIGH - 0.166, 0.055), raise_(drain * 0.05 + (cx, cy), HIGH - 0.173)], "enamel", WHITE)
        with at(p, (cx, cy, HIGH - 0.1735)):  # a strainer in each
            p.lathe([(0.05, 0.0005), (0.046, 0.003), (0.035, 0.0), (0.0005, 0.0012)], "chrome", 20)
            for k in range(5):
                disc(p, (0.021 * math.cos(k * 1.257), 0.021 * math.sin(k * 1.257), 0.0018), 0.0048, "plastic", BLACK, 9)
            p.lathe([(0.006, 0.001), (0.005, 0.013)], "chrome", 5)

    def tea(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        low = np.clip((HIGH - z) / 0.17, 0, 1)
        k = 0.1 * low + 0.12 * np.exp(-(((HIGH - 0.165 - z) / 0.02) ** 2)) + 0.14 * np.exp(-((x - m - 0.02) ** 2 + (y - y1) ** 2) / 0.008)
        return 1 - np.outer(k, (0.7, 1.0, 1.7))
    age(p, first, tea)
    ty = y1 - 0.028
    soft(p, (m - 0.105, ty - 0.024, rim), (m + 0.105, ty + 0.024, rim + 0.02), 0.009, "chrome", PLAIN, "b")
    p.lathe([(0.021, 0), (0.0205, 0.004), (0.0175, 0.012), (0.0145, 0.0155), (0.0145, 0.022), (0.0115, 0.0235)], "chrome", 18, (m, ty, rim + 0.02))
    p.tube(bend([(m, ty, rim + 0.03), (m, ty, rim + 0.13), (m + 0.012, ty - 0.03, rim + 0.185), (m + 0.045, ty - 0.1, rim + 0.195), (m + 0.07, ty - 0.155, rim + 0.165), (m + 0.075, ty - 0.166, rim + 0.135)], 3), 0.0105, "chrome", 10, caps=False)
    p.lathe([(0.0005, 0.0), (0.0132, 0.0), (0.0132, 0.018), (0.0105, 0.021)], "chrome", 16, (m + 0.075, ty - 0.166, rim + 0.118))
    for s in (-1, 1):
        with at(p, (m + s * 0.085, ty, rim + 0.02), 20 * s):
            p.lathe([(0.0185, 0), (0.0118, 0.012), (0.0125, 0.02), (0.0195, 0.029), (0.0165, 0.0385), (0.0005, 0.041)], "chrome", 14)
            for k in range(2):
                c, s_ = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
                p.tube([(q * c, q * s_, 0.032 + 0.002 * (abs(q) / 0.03)) for q in (-0.0345, -0.0325, -0.017, 0.017, 0.0325, 0.0345)], [0.003, 0.0066, 0.0046, 0.0046, 0.0066, 0.003], "chrome", 8)
            disc(p, (0, 0, 0.0415), 0.0065, "plastic", srgb("#a02420" if s < 0 else "#24407a", "plastic"), 16)


def coils(p: Mesh, r: float, z: float, turns: float = 3.6) -> None:
    """An electric ring: one flat tube wound up, black from use, on its three-armed foot."""
    n = round(turns * 18)
    t = np.linspace(0, turns * 2 * math.pi, n + 1)
    k = r - 0.0175 * t / (2 * math.pi)
    p.tube(np.c_[k * np.cos(t), k * np.sin(t), np.full(n + 1, z)], 0.0056, "metal", 4, (0.055, 0.05, 0.05, 0), caps=False)
    for q in (0.4, 2.5, 4.6) if turns > 2 else ():
        c, s = math.cos(q), math.sin(q)
        p.poly([(0.012 * c + 0.003 * s, 0.012 * s - 0.003 * c, z - 0.0055), (r * 1.08 * c + 0.003 * s, r * 1.08 * s - 0.003 * c, z - 0.0055), (r * 1.08 * c - 0.003 * s, r * 1.08 * s + 0.003 * c, z - 0.0055), (0.012 * c - 0.003 * s, 0.012 * s + 0.003 * c, z - 0.0055)], "metal", (0.3, 0.29, 0.28, 0))


def clock_face(p: Mesh, r: float, hour: float, minute: float, dial: str = "#d8d0b8") -> None:
    """Upright, its middle at the origin: a ring of chrome, a dial with strokes for the hours, hands."""
    n = 30
    t = np.arange(n) / n * 2 * math.pi
    turned = lambda k, y: np.c_[r * k * np.cos(t), np.full(n, y), r * k * np.sin(t)]
    loops(p, [turned(1.12, 0), turned(1.08, -0.007), turned(0.99, -0.002)], "chrome", (0.5, 0.48, 0.44, 0))
    p.poly(turned(0.99, -0.002), "paint", srgb(dial))
    for i in range(12):
        q = i * math.pi / 6
        c, s, w = math.cos(q), math.sin(q), r * (0.03 if i % 3 else 0.055)
        p.poly([(a * s + b * c, -0.0024, a * c - b * s) for a, b in ((r * 0.78, -w), (r * 0.78, w), (r * 0.92, w), (r * 0.92, -w))][::-1], "plastic", BLACK)
    for k, (turn, long, w) in enumerate(((hour / 12 + minute / 720, 0.5, 0.05), (minute / 60, 0.76, 0.034))):
        q = turn * 2 * math.pi
        c, s = math.cos(q), math.sin(q)
        p.poly([(r * (a * s + b * c), -0.0034 - 0.001 * k, r * (a * c - b * s)) for a, b in ((-0.14, -w), (-0.14, w), (long, w * 0.4), (long, -w * 0.4))][::-1], "plastic", BLACK)
    disc_front(p, 0, -0.0048, 0, r * 0.07, PLAIN, 12, "chrome")


def stove(a: Asset) -> None:
    """Harvest gold, of 1974, and it will see them all out. Its hood's bulb is what they leave on at night."""
    p = a.near
    y = (STOVE[0] + STOVE[1]) / 2
    w, f, z = 0.374, -0.645, HIGH + 0.006
    pale = srgb("#d8d0b8", "plastic")
    with on(p, "E", RIGHT, y):
        first = mark(p)
        p.box((-w, f + 0.03, 0.07), (w, 0, z - 0.03), "enamel", dim(GOLD, 0.92), skip="kbt")
        p.box((-w + 0.004, f + 0.06, 0.0), (w - 0.004, -0.004, 0.084), "paint", (0.05, 0.045, 0.04, 0), skip="bk")  # what it stands on: closed, or the hood's light came out under it
        soft(p, (-w - 0.003, f - 0.02, z - 0.034), (w + 0.003, -0.06, z), 0.011, "enamel", GOLD, "kb", {"t": (6, 4)})
        soft(p, (-w + 0.006, f - 0.028, 0.268), (w - 0.006, f + 0.026, 0.842), 0.012, "enamel", dim(GOLD, 1.04), "k", {"f": (3, 5)})  # the oven's door
        soft(p, (-w + 0.006, f - 0.02, 0.085), (w - 0.006, f + 0.026, 0.256), 0.01, "enamel", GOLD, "k", {"f": (4, 1)})
        quad(p, -w, 0.08, w, z - 0.03, "rubber", (0.4, 0.38, 0.36, 0), f + 0.0295)  # what lies in the gaps

        def grease(x: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            k = 0.05 * np.sin(x * 17 + 3 * np.sin(yy * 13)) + 0.2 * np.exp(-(((zz - 0.79) / 0.05) ** 2)) * (np.abs(x) < 0.3)
            for bx, by, r in ((-0.18, -0.48, 0.14), (0.18, -0.48, 0.12), (-0.18, -0.21, 0.12), (0.18, -0.21, 0.14)):
                k = k + 0.2 * np.exp(-(((x - bx) ** 2 + (yy - by) ** 2) / r**2)) * (zz > z - 0.02)
            k = k + 0.18 * np.clip(0.2 - zz, 0, 0.1) / 0.1
            return 1 - np.outer(k, (0.8, 1.0, 1.25))
        age(p, first, grease)
        # Its window, in a black mask with a rim of chrome
        q = lambda g, d: np.array([(x_, d, z_) for x_, z_ in oblong(-0.215 + g, 0.39 + g, 0.215 - g, 0.655 - g, 0.02, 2)])
        face = f - 0.028
        loops(p, [q(0, face + 0.0002), q(0.002, face - 0.004), q(0.008, face - 0.004), q(0.011, face - 0.001)], "chrome", (0.44, 0.42, 0.39, 0))
        p.poly(q(0.011, face - 0.001), "glass_dark", (0.6, 0.5, 0.42, 0))
        for zz in (0.47, 0.545):  # the racks behind it, more guessed than seen
            quad(p, -0.18, zz, 0.18, zz + 0.0035, "glass_dark", (1, 0.95, 0.9, 0), face - 0.0013)
        p.tube(bend([(-0.29, face - 0.001, 0.755), (-0.287, face - 0.03, 0.756), (-0.262, face - 0.045, 0.757), (0.262, face - 0.045, 0.757), (0.287, face - 0.03, 0.756), (0.29, face - 0.001, 0.755)], 2)[[0, 1, 2, 4, 6, 8, 9, 10]], 0.0095, "chrome", 7, caps=False)
        for s in (-1, 1):
            soft(p, (s * 0.29 - 0.018, face - 0.008, 0.737), (s * 0.29 + 0.018, face + 0.001, 0.773), 0.004, "chrome", (0.42, 0.41, 0.39, 0), "k")
        quad(p, -0.13, 0.222, 0.13, 0.232, "plastic", BLACK, f - 0.0203)  # where the drawer is taken hold of
        for i, (bx, by, r) in enumerate(((-0.18, -0.48, 0.095), (0.18, -0.48, 0.074), (-0.18, -0.21, 0.074), (0.18, -0.21, 0.095))):
            with at(p, (bx, by, z), 50 * i):
                burnt = np.array([(0.44, 0.42, 0.38, 0), (0.46, 0.44, 0.4, 0), (0.22, 0.17, 0.12, 0), (0.3, 0.26, 0.21, 0)])
                t = np.arange(24) / 24 * 2 * math.pi
                loops(p, [np.c_[r * k * np.cos(t), r * k * np.sin(t), np.full(24, zz)] for k, zz in ((1.25, 0.0002), (1.21, 0.0056), (0.98, 0.0012), (0.2, 0.0008))][: 4 if i in (1, 2) else 3], "chrome", burnt[: 4 if i in (1, 2) else 3])
                coils(p, r, 0.0118, 3.1 if i in (1, 2) else 1.0)  # two of them have something standing on them
        for x_, y_, r, k in ((0.02, -0.5, 0.009, 1), (0.05, -0.47, 0.005, 4), (-0.04, -0.34, 0.006, 7), (0.31, -0.38, 0.007, 3)):  # it boiled over once
            spill(p, blob(x_, y_, r, k, 16), z + 0.0004, "paint", srgb("#4a2814"))
        # Its back, with the clock and six knobs
        soft(p, (-w, -0.082, z - 0.002), (w, -0.0045, z + 0.205), 0.012, "enamel", GOLD, "kb")
        q = lambda g, d: np.array([(x_, d, z_) for x_, z_ in oblong(-w + 0.02 + g, z + 0.028 + g, w - 0.02 - g, z + 0.182 - g, 0.008, 1)])
        loops(p, [q(0, -0.0815), q(0.0015, -0.0855), q(0.006, -0.0855), q(0.0075, -0.0835)], "chrome", (0.46, 0.44, 0.41, 0))
        p.poly(q(0.0075, -0.0835), "glass_dark", (0.75, 0.62, 0.5, 0))
        d = -0.0835
        with at(p, (0, d, z + 0.108)):
            clock_face(p, 0.046, 11, 52)
        for x_ in (-0.085, 0.085):  # its two small knobs, and a lamp that is off
            with at(p, (x_, d, z + 0.105), pitch=90):
                p.lathe([(0.0115, 0), (0.011, 0.002), (0.0095, 0.003), (0.0092, 0.0105), (0.0078, 0.0122), (0.0004, 0.0125)], "chrome", 16)
        with at(p, (0.085, d, z + 0.15), pitch=90):
            p.lathe([(0.004, 0), (0.0036, 0.002), (0.002, 0.0036), (0.0003, 0.004)], "plastic", 12, tint=srgb("#6a1812", "plastic"))
        for i, x_ in enumerate((-0.312, -0.232, -0.152, 0.152, 0.232, 0.312)):
            for k in range(5):  # what is printed round it
                t = math.radians(-120 + 60 * k)
                c, s = math.cos(t), math.sin(t)
                p.poly([(x_ + r_ * s + b * c, d - 0.0004, z + 0.102 + r_ * c - b * s) for r_, b in ((0.03, 0.0008), (0.03, -0.0008), (0.0345, -0.0008), (0.0345, 0.0008))], "plastic", pale)
            quad(p, x_ - 0.014, z + 0.05, x_ + 0.014, z + 0.0535, "plastic", pale, d - 0.0004)
            with at(p, (x_, d, z + 0.102), roll=(0, 0, 0, 0, 30, 0)[i]), at(p, pitch=90):
                p.lathe([(0.0255, 0), (0.0245, 0.0055), (0.0185, 0.0085), (0.0165, 0.0222), (0.0145, 0.0243), (0.0004, 0.0245)], "plastic", 16, tint=BLACK)
                p.bevel_box((-0.0046, -0.0172, 0.012), (0.0046, 0.0172, 0.0312), 0.0018, "plastic", BLACK)
                level(p, -0.001, 0.005, 0.001, 0.0152, 0.0314, "plastic", pale)
        # The hood, bent from one sheet
        z0, z1, h = 1.56, 1.715, -0.47
        first = mark(p)
        prof = [(-0.0045, z0), (h + 0.004, z0), (h, z0 + 0.004), (h, z0 + 0.052), (h + 0.004, z0 + 0.06), (h + 0.13, z1 - 0.004), (h + 0.136, z1), (-0.0045, z1)]
        for (y0, s0), (y1, s1) in pairwise(prof[1:-1]):
            p.poly([(-w, y0, s0), (w, y0, s0), (w, y1, s1), (-w, y1, s1)], "enamel", GOLD)
        for s in (-1, 1):
            p.poly([(s * w, q0, q1) for q0, q1 in prof][::s], "enamel", dim(GOLD, 0.95))
        for u0, u1, q0, q1 in ((-w, w, h + 0.004, h + 0.02), (-w, w, -0.02, -0.0045), (-w, -w + 0.015, h + 0.02, -0.02), (w - 0.015, w, h + 0.02, -0.02)):  # the lip that runs round underneath
            p.poly([(u0, q1, z0), (u1, q1, z0), (u1, q0, z0), (u0, q0, z0)], "enamel", dim(GOLD, 0.8))
        age(p, first, lambda x_, y_, z_: 1 - np.outer(0.22 * np.exp(-(((z_ - z0) / 0.03) ** 2)) + 0.03 * np.sin(x_ * 21), (0.7, 1, 1.3)))
        p.poly([(-w + 0.015, -0.02, z0 + 0.018), (w - 0.015, -0.02, z0 + 0.018), (w - 0.015, h + 0.02, z0 + 0.018), (-w + 0.015, h + 0.02, z0 + 0.018)], "metal", (0.3, 0.27, 0.22, 0))
        # The lens, hot where the bulb lies behind it
        u, v = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
        hot = np.exp(-(u**2 * 1.5 + v**2 * 0.9)).ravel()
        n = 5
        p.add(np.c_[u.ravel() * 0.13, h + 0.12 - v.ravel() * 0.065, z0 + 0.008 + 0.006 * (u**2 + v**2).ravel() / 2], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(4) for i in range(4)], "lit",
              np.c_[np.ones(25), 0.5 + 0.24 * hot, 0.16 + 0.26 * hot, (0.8 + 3.2 * hot) / 8], smooth=True)
        for x_ in (0.22, 0.262):
            soft(p, (x_ - 0.013, h - 0.006, z0 + 0.02), (x_ + 0.013, h, z0 + 0.038), 0.002, "plastic", BLACK, "k")
        quad(p, -0.03, z0 + 0.022, 0.03, z0 + 0.034, "chrome", (0.4, 0.38, 0.33, 0), h - 0.0008)
        a.lamp("ceiling", (0, h + 0.12, z0 - 0.05), 0.34, (1, 0.66, 0.36), 0.06, "kitchen")


def grip(p: Mesh, x: float, y: float, z0: float, z1: float) -> None:
    """A refrigerator's handle: one long bow, wider than it is thick, on two feet."""
    m = (z0 + z1) / 2
    with at(p, (x, y, 0), scale=(1.45, 1, 1)):
        way = bend([(0, 0, z0 + 0.012), (0, -0.026, z0 + 0.02), (0, -0.043, z0 + 0.06), (0, -0.047, m), (0, -0.043, z1 - 0.06), (0, -0.026, z1 - 0.02), (0, 0, z1 - 0.012)], 2)
        p.tube(way, np.interp(np.arange(13), (0, 1, 3, 5, 7, 9, 11, 12), (0.0125, 0.012, 0.0102, 0.009, 0.009, 0.0102, 0.012, 0.0125)), "chrome", 10, (0.52, 0.51, 0.48, 0), caps=False)
    for z in (z0 + 0.012, z1 - 0.012):
        soft(p, (x - 0.021, y - 0.0045, z - 0.024), (x + 0.021, y + 0.001, z + 0.024), 0.003, "chrome", (0.44, 0.43, 0.4, 0), "k")


def tooth(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """What the years have done to its doors."""
    k = 0.035 * np.sin(x * 9 + 4 * np.sin(z * 5)) + 0.13 * np.clip(0.5 - z, 0, 0.5)
    for zz in (0.95, 1.3):
        k = k + 0.13 * np.exp(-(((x - 0.13) / 0.09) ** 2 + ((z - zz) / 0.14) ** 2)) * (y < 6.71)
    k = k + 0.12 * np.exp(-(((z - 1.17) / 0.02) ** 2))
    return 1 - np.outer(k, (0.6, 1.0, 1.7))


def fridge(a: Asset) -> None:
    """Almond, of 1979, gone the colour of a tooth; round the handles darker."""
    p = a.near
    x0, x1, f = 0.08, 0.82, 6.69
    first = mark(p)
    soft(p, (x0 + 0.004, f + 0.082, 0.03), (x1 - 0.004, BACK - 0.03, 1.7), 0.012, "enamel", dim(ALMOND, 0.97), "kb", {"r": (2, 4), "l": (1, 4)})
    for z0, z1 in ((0.088, 1.165), (1.179, 1.704)):
        soft(p, (x0, f, z0), (x1, f + 0.066, z1), 0.016, "enamel", ALMOND, "k", {"f": (6, 7 if z0 < 1 else 4)})

    age(p, first, tooth)
    # Between the doors and the case a gasket, grey with age; behind the kick plate it is dark
    for z0, z1 in ((0.098, 1.155), (1.189, 1.694)):
        for g, y0, y1, t in ((0.012, f + 0.065, f + 0.07, 0.3), (0.007, f + 0.07, f + 0.083, 0.42)):
            p.box((x0 + g, y0, z0), (x1 - g, y1, z1), "plastic", (t, t * 0.95, t * 0.85, 0), skip="fk")
    quad(p, x0 + 0.01, 0.0, x1 - 0.01, 0.09, "plastic", dim(BLACK, 0.6), f + 0.07)
    for i in range(5):
        p.box((x0 + 0.02, f + 0.05, 0.012 + 0.015 * i), (x1 - 0.02, f + 0.068, 0.02 + 0.015 * i), "plastic", srgb("#3a352c", "plastic"), skip="klr")
    for x in (x0 + 0.05, x1 - 0.05):
        p.box((x - 0.018, f + 0.09, 0), (x + 0.018, f + 0.14, 0.04), "rubber", skip="bt")
    grip(p, 0.125, f, 0.74, 1.13)
    grip(p, 0.125, f, 1.205, 1.46)
    soft(p, (x1 - 0.09, f + 0.004, 1.704), (x1 - 0.012, f + 0.11, 1.722), 0.004, "enamel", dim(ALMOND, 0.95), "b")  # over the upper hinge
    soft(p, (0.71, f - 0.0018, 1.652), (0.79, f, 1.667), 0.0008, "chrome", (0.46, 0.44, 0.4, 0), "k")  # the maker's plate, rubbed blank
    a.solid_box(0.06, 6.68, 0.85, BACK)
    a.sound("hum", (0.45, 7.2, 0.3))


def laundry(a: Asset) -> None:
    """The washer is new, the dryer has outlived two of them."""
    p = a.near
    for y, t, dryer in ((4.79, WHITE, False), (5.49, ALMOND, True)):
        with on(p, "W", LEFT, y):
            f, first = -0.66, mark(p)
            soft(p, (-0.335, f, 0.05), (0.335, -0.02, 0.892), 0.012, "enamel", t, "kbt", {"f": (1, 4)}, True)
            quad(p, -0.31, 0, 0.31, 0.055, "plastic", dim(BLACK, 0.7), f + 0.05)
            soft(p, (-0.338, f - 0.008, 0.892), (0.338, -0.02, 0.921), 0.011, "enamel", t, "kb", None, True)
            soft(p, (-0.335, -0.165, 0.921), (0.335, -0.02, 1.085), 0.016, "enamel", dim(t, 0.97), "kb")
            age(p, first, lambda x_, y_, z_, d=dryer: 1 - np.outer((0.2 if d else 0.1) * np.clip(0.35 - z_, 0, 0.35) / 0.35 + 0.02 * np.sin(x_ * 11 + z_ * 6), (0.7, 1, 1.5)))
            q = [np.array([(x_, d, z_) for x_, z_ in oblong(-0.31 + g, 0.942 + g, 0.31 - g, 1.066 - g, 0.01, 1)]) for g, d in ((0, -0.1645), (0.004, -0.1685), (0.0075, -0.1665))]
            loops(p, q, "chrome", (0.46, 0.45, 0.43, 0))
            p.poly(q[-1], "plastic", srgb("#3a3630" if dryer else "#7a8088", "plastic"))
            for x in ((-0.2, 0.22) if dryer else (0.2, 0.08, -0.1)):
                with at(p, (x, -0.1665, 1.004), pitch=90):
                    p.lathe([(0.033, 0), (0.0325, 0.003), (0.0265, 0.0075), (0.0245, 0.0115), (0.0232, 0.0225), (0.021, 0.0254), (0.0004, 0.026)], "chrome", 20, tint=(0.5, 0.49, 0.47, 0))
                    p.box((-0.0015, 0.008, 0.024), (0.0015, 0.022, 0.0272), "plastic", BLACK, skip="b")
                quad(p, x - 0.02, 0.95, x + 0.02, 0.9535, "plastic", ENAMEL, -0.1668)
            if dryer:
                soft(p, (-0.24, f - 0.02, 0.3), (0.24, f + 0.001, 0.76), 0.014, "enamel", dim(t, 1.02), "k", None, True)
                p.box((0.13, f - 0.034, 0.69), (0.215, f - 0.018, 0.703), "chrome", skip="k")
                quad(p, 0.135, 0.665, 0.21, 0.69, "enamel", dim(t, 0.5), f - 0.0203)
            else:
                q = [raise_(oblong(-0.28 + g, f + 0.05 + g, 0.28 - g, -0.2 - g, 0.03, 2), z) for g, z in ((0, 0.9213), (0.004, 0.9188), (0.007, 0.9213), (0.012, 0.9235))]
                loops(p, q, "enamel", [dim(t, 0.8), dim(t, 0.35), dim(t, 0.9), t], cap=True)
    a.solid_box(LEFT, 4.44, LEFT + 0.67, 5.85)




# --- Made anew in round four
def in_folds(p: Mesh, w: float, d: float, h: float, tint: Tint, mat: str, seed: int = 0) -> float:
    """A towel folded in three and then in half: from in front one sees two fat turns of cloth, from the side how it goes in and out. Middle at the origin; gives how high it lies."""
    for j in range(2):  # two fat turns, the upper one pushed back a little
        lie = 0.004 * math.sin(seed * 2.1 + j)
        puff(p, (-w / 2 + lie, -d / 2 + 0.005 * j, h / 2 * j * 0.94), (w / 2 + lie, d / 2, h / 2 * (j + 1)), h * 0.24, mat, dim(tint, 0.93 + 0.1 * j), 0.0015, skip="bk", wob=0.0016, seed=seed + j)
        for s in (-1, 1):  # and in each the cloth lies double
            x, z = s * (w / 2 + 0.0016) + lie, h / 2 * (j + 0.5)
            p.poly([(x, -d / 2 + 0.014, z - 0.0012), (x, d / 2 - 0.01, z - 0.0012), (x, d / 2 - 0.01, z + 0.0012), (x, -d / 2 + 0.014, z + 0.0012)][::s], mat, dim(tint, 0.4))
    return h * 0.985


def wash_basket(p: Mesh, dyes: Sequence[str]) -> None:
    """Of plastic, oval, cut through in rows of slots, two grips; the wash still warm in a heap, a leg of something over the side."""
    t = srgb("#c8c4b4", "plastic")
    n = 32
    a = np.arange(n) / n * 2 * math.pi
    size = lambda z: (0.2 + 0.28 * z, 0.145 + 0.24 * z)
    ring_ = lambda z, g=0.0: np.c_[(size(z)[0] + g) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8, (size(z)[1] + g) * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.8, np.full(n, z)]
    zs = (0.0, 0.004, 0.034, 0.054, 0.068, 0.088, 0.102, 0.122, 0.136, 0.156, 0.178, 0.198)
    f, tone = [], []
    for j in range(len(zs) - 1):
        slot = j in (2, 4, 6, 8)
        for i in range(n):
            grip = j == 9 and i % 16 in (14, 15, 0, 1)
            f.append((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))
            tone.append(dim(t, 0.16 if (slot and i % 4 != 3) or grip else 0.96 + 0.04 * (j % 2)))
    patch(p, np.vstack([ring_(z, 0.0 if z else -0.006) for z in zs]), f, "plastic", tone, smooth=True)
    loops(p, [ring_(0.198), ring_(0.2, 0.009), ring_(0.206, 0.011), ring_(0.21, 0.006), ring_(0.208, -0.003), ring_(0.12, -0.012)], "plastic", [t, t, dim(t, 1.06), t, dim(t, 0.9), dim(t, 0.4)])
    # The wash: hills and gullies, and other things thrown on top of the first
    high = lambda x, y: 0.163 + 0.08 * (1 - np.clip((x / 0.24) ** 2 + (y / 0.18) ** 2, 0, 1)) + (0.013 * np.sin(x * 38 + 3 * np.sin(y * 22)) + 0.009 * np.sin(y * 80 + 4 * np.sin(x * 21))) * np.clip(1.1 - np.hypot(x / 0.24, y / 0.18), 0, 1)
    for i, (cx, cy, rx, ry, m) in enumerate(((0, 0, 0.24, 0.18, 10), (0.095, -0.045, 0.125, 0.1, 8), (-0.11, 0.03, 0.12, 0.11, 8), (0.02, 0.095, 0.13, 0.08, 6))):
        u, v = np.meshgrid(np.linspace(-1, 1, m + 1), np.linspace(-1, 1, m + 1))
        x, y = u * np.sqrt(1 - v**2 / 2), v * np.sqrt(1 - u**2 / 2)
        r, a_ = np.hypot(x, y), np.arctan2(y, x)
        wave = 1 + 0.12 * np.sin(a_ * 3 + i * 2) * (i > 0) + 0.06 * np.sin(a_ * 7 + i) * (i > 0)
        x, y = cx + x * rx * wave, cy + y * ry * wave
        z = high(x, y) + (i > 0) * (0.02 * (1 - r**4) + 0.007 * np.sin(x * 60 * math.cos(i) + y * 60 * math.sin(i) + i) * (1.05 - r**2) - 0.007 * (r > 0.98))
        k, dye = m + 1, srgb(dyes[(5, 1, 2, 0)[i]], "cloth_plain")
        low = np.clip((z - 0.17) / 0.09, 0, 1).ravel()
        p.add(np.stack([x, y, z], -1).reshape(-1, 3), [(j * k + q, j * k + q + 1, (j + 1) * k + q + 1, (j + 1) * k + q) for j in range(m) for q in range(m)], "cloth_plain", np.c_[np.outer(0.8 + 0.28 * low, dye[:3]), 0 * low], smooth=True)
    # A child's tights
    red, dark = srgb("#b83e30", "wool"), srgb("#7a2820", "wool")
    path = bend([(0.07, -0.1, 0.2), (0.085, -0.17, 0.214), (0.09, -0.207, 0.206), (0.094, -0.205, 0.15), (0.088, -0.188, 0.07), (0.098, -0.184, 0.028)], 3)
    w = np.interp(np.arange(len(path)), (0, len(path) - 1), (0.026, 0.017))
    for s in (1, -1):
        v_ = np.vstack([path + np.c_[c * w, 0 * w - s * (0.0035 * (1 - c * c) + 0.001), 0 * w] for c in (-1, 0, 1)])
        m = len(path)
        p.add(v_, [((j + 1) * m + i, j * m + i, j * m + i + 1, (j + 1) * m + i + 1)[::s] for j in range(2) for i in range(m - 1)], "wool", red if s > 0 else dark, smooth=True)


def iron(p: Mesh) -> None:
    """On its heel, its sole toward -y, its flex wound round it and tucked in."""
    b = srgb("#5a7a8a", "plastic")
    k = np.array([(0.038, 0.0), (0.053, 0.014), (0.053, 0.08), (0.036, 0.155), (0.016, 0.2), (0.0, 0.215), (-0.016, 0.2), (-0.036, 0.155), (-0.053, 0.08), (-0.053, 0.014), (-0.038, 0.0)])
    r = lambda g, y, c=0.09: np.c_[k[:, 0] * g, np.full(len(k), y), c + (k[:, 1] - c) * g]
    loops(p, [r(0.995, -0.052), r(1.0, -0.05), r(1.0, -0.044), r(0.96, -0.042)][::-1], "chrome", (0.55, 0.55, 0.56, 0), cap=True)
    for i in range(5):  # holes for the steam
        for s in (-1, 1) if i else (0,):
            disc_front(p, s * (0.034 - 0.0055 * i), -0.0525, 0.055 + 0.024 * i if i else 0.185, 0.0026, (0.05, 0.05, 0.05, 0), 6, "plastic")
    loops(p, [r(0.96, -0.042), r(0.95, -0.03), r(0.86, -0.012), r(0.6, 0.0)], "plastic", [dim(b, 0.7), b, b, dim(b, 1.1)], cap=False)
    p.poly(r(0.6, 0.0)[::-1], "plastic", b)
    p.box((-0.04, -0.038, 0.0), (0.04, 0.012, 0.012), "plastic", BLACK, skip="b")
    p.tube(bend([(0, -0.012, 0.018), (0, 0.032, 0.02), (0, 0.047, 0.05), (0, 0.045, 0.105), (0, 0.03, 0.142), (0, -0.008, 0.15)], 2), [0.013, 0.013, 0.0135, 0.0135, 0.014, 0.014, 0.0135, 0.0125, 0.012, 0.0115, 0.011], "plastic", 9, BLACK)
    with at(p, (0, 0.001, 0.088), pitch=-90):
        p.lathe([(0.024, 0), (0.0235, 0.007), (0.019, 0.01), (0.0004, 0.0105)], "plastic", 14, tint=srgb("#c8c4b4", "plastic"))
    t = np.linspace(0, 4 * math.pi, 17)
    p.tube(np.c_[0.047 * np.cos(t), 0.004 + 0.02 * np.sin(t), 0.02 + 0.0035 * t / math.pi], 0.003, "cloth_plain", 4, srgb("#2a2a2c", "cloth_plain"))


def walker(p: Mesh) -> None:
    """He goes about in it: a skirt with wheels in it, crossed legs that fold, a tray round a sling of cloth, beads on a wire. Its front toward -y."""
    blue, pale = srgb("#4a7a9a", "plastic"), srgb("#c8c0a8", "plastic")
    oval = lambda x, y0, y1, r, z, n=5: raise_(oblong(-x, y0, x, y1, r, n), z)
    # Below: a bumper, hollow, a rail of rubber round it
    loops(p, [oval(0.285, -0.285, 0.275, 0.2, 0.034), oval(0.298, -0.298, 0.288, 0.21, 0.04), oval(0.302, -0.302, 0.292, 0.212, 0.06), oval(0.29, -0.29, 0.28, 0.204, 0.08), oval(0.25, -0.25, 0.24, 0.172, 0.085), oval(0.236, -0.236, 0.226, 0.162, 0.034)], "plastic", [dim(pale, 0.7), pale, pale, dim(pale, 1.05), dim(pale, 0.95), dim(pale, 0.5)])
    loops(p, [oval(0.3015, -0.3015, 0.2915, 0.212, 0.046), oval(0.307, -0.307, 0.297, 0.216, 0.05), oval(0.307, -0.307, 0.297, 0.216, 0.057), oval(0.3015, -0.3015, 0.2915, 0.212, 0.061)], "rubber")
    for i, (x, y) in enumerate(((-0.2, -0.2), (0.2, -0.2), (-0.2, 0.19), (0.2, 0.19), (0.0, -0.268), (0.0, 0.258))):
        p.lathe([(0.012, 0.028), (0.013, 0.05), (0.008, 0.06)], "plastic", 8, (x * 1.12, y * 1.0, 0), BLACK)
        with at(p, (x * 1.12, y, 0.0205), 35 + 70 * i), at(p, pitch=90):
            p.lathe([(0.0005, -0.011), (0.0205, -0.0085), (0.0205, 0.0085), (0.0005, 0.011)], "plastic", 12, tint=BLACK)
    for s in (-1, 1):  # crossed tubes to either side, riveted in the middle
        for a_, b_ in ((-0.19, 0.17), (0.17, -0.19)):
            x = s * (0.249 + 0.006 * (a_ > 0))
            p.tube([(x, a_, 0.08), (x - s * 0.012, (a_ + b_) / 2, 0.235), (x - s * 0.024, b_, 0.39)], 0.0078, "chrome", 7, (0.55, 0.55, 0.55, 0), caps=False)
        with at(p, (s * 0.252, -0.01, 0.235), roll=90 * s):
            p.lathe([(0.011, 0), (0.0105, 0.004), (0.0004, 0.006)], "plastic", 9, tint=BLACK)
    # Above: one moulding, wide in front for a tray with a rim
    hole = lambda g, z: raise_(oblong(-0.145 - g, -0.1 - g, 0.145 + g, 0.175 + g, 0.13 + g, 5), z)
    loops(p, [oval(0.255, -0.262, 0.232, 0.15, 0.388), oval(0.272, -0.282, 0.248, 0.16, 0.398), oval(0.276, -0.287, 0.252, 0.163, 0.42), oval(0.27, -0.28, 0.246, 0.16, 0.432), oval(0.258, -0.266, 0.234, 0.15, 0.43), oval(0.25, -0.256, 0.226, 0.145, 0.42), hole(0.03, 0.42), hole(0.018, 0.428), hole(0.006, 0.432), hole(-0.002, 0.424), hole(0.0, 0.392)], "plastic",
          [dim(blue, 0.6), dim(blue, 0.8), blue, dim(blue, 1.1), dim(blue, 1.05), dim(blue, 0.85), blue, blue, dim(blue, 1.1), blue, dim(blue, 0.5)])
    loops(p, [oval(0.255, -0.262, 0.232, 0.15, 0.388), hole(0.0, 0.392)][::-1], "plastic", dim(blue, 0.4))
    # The sling, sagging from eight snaps, two holes for his legs
    cloth_ = srgb("#c8a848", "cloth_plain")
    down = [hole(-0.001, 0.415), hole(-0.012, 0.36), hole(-0.03, 0.29), hole(-0.055, 0.225), hole(-0.085, 0.205)]
    loops(p, [q[::-1] for q in down][::-1], "cloth_plain", [dim(cloth_, k) for k in (0.55, 0.6, 0.75, 0.9, 1.05)])  # within
    p.poly(down[-1], "cloth_plain", dim(cloth_, 0.6))
    loops(p, [d * (1.012, 1.012, 1) - (0, 0, 0.002) for d in down][::-1], "cloth_plain", [dim(cloth_, k) for k in (0.7, 0.75, 0.85, 0.9, 0.95)], first=True)
    for s in (-1, 1):
        t = np.arange(12) / 12 * 2 * math.pi
        p.add(np.c_[s * 0.052 + 0.03 * np.cos(t), -0.052 + 0.0 * t, 0.262 + 0.036 * np.sin(t)] + np.c_[0 * t, 0.024 - 0.02 * np.sin(t), 0 * t], [range(12)[::-1]], "cloth_plain", dim(cloth_, 0.15))
    p.tube(bend([(-0.1, -0.215, 0.42), (-0.09, -0.215, 0.475), (0.0, -0.215, 0.495), (0.09, -0.215, 0.475), (0.1, -0.215, 0.42)], 3), 0.0038, "chrome", 6, caps=False)
    for i, hue in enumerate(("#c02a2a", "#d8a020", "#20803a", "#c8c4b8")):
        x = -0.062 + 0.034 * i
        ball(p, (x, -0.215, 0.495 - 0.021 * (x / 0.09) ** 2), 0.0165, "plastic", srgb(hue, "plastic"), 10, 6)
    with at(p, (0.19, -0.17, 0.4205), 40):  # half a rusk, and what came off it
        p.bevel_box((-0.024, -0.015, 0), (0.024, 0.015, 0.011), 0.005, "paint", srgb("#b08848"))
        for k in range(3):
            crumb(p, 0.03 + 0.008 * k, -0.01 + 0.011 * k, 0.0004, np.random.default_rng(k + 40))


def foil(p: Mesh, rng: np.random.Generator) -> None:
    """Pinched down round a plate of 0.13: smooth over what is under it, in rays at the rim, small flat facets all over."""
    prof = np.array([(0.128, 0.0125), (0.1375, 0.0135), (0.141, 0.0205), (0.136, 0.0235), (0.122, 0.0285), (0.11, 0.042), (0.094, 0.057), (0.072, 0.066), (0.046, 0.0715), (0.02, 0.074)])
    k, on_ = 60, np.linspace(0, len(prof) - 1, 19)  # small facets: large ones read as a cut stone
    prof = np.c_[np.interp(on_, range(len(prof)), prof[:, 0]), np.interp(on_, range(len(prof)), prof[:, 1])]
    v = []
    for j, (r, z) in enumerate(prof):
        j = j / 2
        for i in range(k):
            q = (i + 0.5 * (int(2 * j) % 2) + 0.35 * float(rng.uniform(-1, 1))) / k * 2 * math.pi
            hill = 0.007 * math.sin(q * 2 + 1) + 0.005 * math.sin(q * 3 + 2)
            rays = 0.0035 * math.sin(i / 2 * math.pi + 0.8) * math.exp(-((j - 3) ** 2) / 3)
            d = rays + 0.0022 * float(rng.uniform(-1, 1))
            v.append(((r + d + hill * (j > 3)) * math.cos(q), (r + d + hill * (j > 3)) * math.sin(q), z + abs(rays) * 0.8 + 0.0016 * float(rng.uniform(-1, 1)) + hill * (j > 5)))
    f = []
    for j in range(len(prof) - 1):
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i
            f += [(a, b, d), (b, c, d)] if j % 2 == 0 else [(a, b, c), (a, c, d)]
    f.append(tuple(range((len(prof) - 1) * k, len(prof) * k)))
    patch(p, np.array(v), f, "chrome", [(g, g, g * 1.03, 0) for g in (float(rng.uniform(0.5, 0.58)) for _ in f)], smooth=False)


def painted_plate(p: Mesh, r: float, dye: Tint, n: int) -> None:
    """Her mother's, on the wall by a wire: fluted rim, a band, a spray of flowers done by one quick brush. Face along +z, its foot at z 0."""
    white, leaf, m = srgb("#cdc7b6", "glaze"), srgb("#5a6f46", "glaze"), 35
    t = np.arange(m) / m * 2 * math.pi
    ring_ = lambda k, z, wave=0.0: np.c_[(r * k * (1 + wave * np.cos(t * 7)))[:, None] * np.c_[np.cos(t), np.sin(t)], np.full(m, z)]
    loops(p, [ring_(0.78, 0.0), ring_(0.985, 0.0165, 0.02), ring_(1.0, 0.0185, 0.022), ring_(0.985, 0.0205, 0.022), ring_(0.9, 0.0186, 0.01), ring_(0.7, 0.0125), ring_(0.64, 0.0088), ring_(0.35, 0.0068)], "glaze", [dim(white, 0.8), white, dye, dye, white, white, white, white], cap=True)
    loops(p, [ring_(0.685, 0.0121), ring_(0.665, 0.0109)], "glaze", dye)
    for q in range(7):  # a sprig in each flute
        a = q * 2 * math.pi / 7 + math.pi / 7
        c, s = math.cos(a), math.sin(a)
        for k, w, tone in ((0.8, 0.034, dye), (0.8, 0.012, white)):
            p.poly([(r * (k * c) + r * w * math.cos(b), r * (k * s) + r * w * math.sin(b), 0.0158 + 0.0007 * (w < 0.02)) for b in np.arange(6) * math.pi / 3], "glaze", tone)
    for q, long in ((0.3, 0.5), (1.25, 0.42), (2.5, 0.52), (3.6, 0.36), (4.4, 0.5), (5.6, 0.4)):  # and the bunch in the middle
        q += 0.4 * n
        c, s = math.cos(q), math.sin(q)
        turn = lambda u, v, c=c, s=s: (r * (u * c - v * s), r * (u * s + v * c))
        p.poly([(*turn(u, v), 0.0092) for u, v in ((0.04, -0.008), (long * 0.7, -0.012), (long * 0.7, 0.012), (0.04, 0.008))], "glaze", leaf)
        for e in (-1, 1):
            p.poly([(*turn(u, v), 0.0095) for u, v in ((long * 0.3, 0), (long * 0.45, 0.055 * e), (long * 0.66, 0.06 * e), (long * 0.5, 0.012 * e))][::e], "glaze", leaf)
        x, y = turn(long * 0.82, 0)
        for b in range(5):
            u = b * 2 * math.pi / 5 + q
            p.poly([(x + r * (d * math.cos(u) - w * math.sin(u)), y + r * (d * math.sin(u) + w * math.cos(u)), 0.0098 + 0.0001 * b) for d, w in ((0.01, 0), (0.06, -0.034), (0.088, 0), (0.06, 0.034))], "glaze", dye)
        disc(p, (x, y, 0.0106), r * 0.024, "glaze", srgb("#c89a30", "glaze"), 7)
    for q in (0.25 * math.pi, 0.75 * math.pi, 1.25 * math.pi, 1.75 * math.pi):  # the wire's four claws
        c, s = math.cos(q), math.sin(q)
        p.tube([(r * 1.0 * c, r * 1.0 * s, 0.006), (r * 1.03 * c, r * 1.03 * s, 0.021), (r * 0.965 * c, r * 0.965 * s, 0.0225)], 0.0014, "chrome", 4, BRASS_C, caps=False)


def round_the(p: Mesh, r: float, draw: Callable[[], object]) -> None:
    """What is drawn flat at y 0 lies round a jar of radius r whose middle is the origin."""
    first = mark(p)
    draw()
    bent(p, first, lambda x, z: np.sqrt(np.clip(r * r - x * x, 0, None)))


# --- The kitchen, small
def baking(a: Asset) -> None:
    """Where the girl stood on a chair: one half iced under her knife, six done, seven bare, and everything white."""
    p, rng = a.near, np.random.default_rng(24)
    ice = ("#dcd8cc", "#b02a2a", "#2f7a44")
    with at(p, (0, 0, HIGH)):
        for x, y, r, k in ((2.62, 6.95, 0.085, 2), (2.73, 6.88, 0.045, 5), (3.09, 7.0, 0.05, 1), (2.53, 6.86, 0.025, 8), (3.27, 7.04, 0.07, 3)):  # flour, most of it brushed aside
            half = tuple((a_ + b_) / 2 for a_, b_ in zip(srgb("#b3a183", "trim"), FLOUR))
            spill(p, blob(x + 0.006, y + 0.003, r * 1.3, k + 1, 36, 0.7), 0.0007 + k * 1e-5, "trim", half)  # thin at its rim
            spill(p, blob(x, y, r * 0.8, k, 32, 0.7), 0.0012 + k * 1e-4, "trim", dim(FLOUR, 0.92))
        for i in range(1):  # and where it was blown
            x, y = 2.72 + float(rng.normal(0, 0.17)), 6.98 + float(rng.normal(0, 0.07))
            if y > FACE + 0.015 and x < 3.3:
                r = float(rng.uniform(0.0012, 0.005))
                spill(p, [(x + r * math.cos(t + i), y + r * math.sin(t + i) * 0.7) for t in (0, 1.9, 4.1)], 0.0009 + 0.00001 * i, "trim", dim(FLOUR, 0.85))
        with at(p, (2.38, 7.08, 0), -7):  # the sheet from the oven, burnt brown in its corners
            tin = np.array([(0.24, 0.23, 0.22, 0), (0.4, 0.39, 0.37, 0), (0.34, 0.33, 0.31, 0), (0.2, 0.18, 0.16, 0), (0.26, 0.245, 0.23, 0)])
            rim = lambda g, z: raise_(oblong(-0.2 + g, -0.145 + g, 0.2 - g, 0.145 - g, 0.02, 2), z)
            loops(p, [rim(0.012, 0.001), rim(0, 0.018), rim(0.004, 0.0195), rim(0.014, 0.0045), rim(0.03, 0.004)], "metal", tin, cap=True)
            for i in range(8):
                if i == 5:  # his crumbs
                    for _ in range(5):
                        crumb(p, -0.046 + float(rng.normal(0, 0.02)), 0.061 + float(rng.normal(0, 0.016)), 0.0042, rng)
                    continue
                with at(p, (-0.138 + 0.092 * (i % 4), -0.064 + 0.125 * (i // 4), 0.0042), float(rng.uniform(-25, 25))), at(p, pitch=-90):
                    biscuit(p, ("star", "tree", "man", "tree", "man", "star", "star", "tree")[i], 0.042, seed=i)
        with at(p, (2.90, 7.12, 0), 11):  # the rack
            wire: Tint = (0.4, 0.4, 0.41, 0)
            p.tube([(-0.17, -0.115, 0.03), (0.17, -0.115, 0.03), (0.17, 0.115, 0.03), (-0.17, 0.115, 0.03), (-0.17, -0.115, 0.03)], 0.0025, "chrome", 4, wire, caps=False)
            for i in range(9):
                p.tube([(-0.15 + 0.0375 * i, -0.115, 0.032), (-0.15 + 0.0375 * i, 0.115, 0.032)], 0.0013, "chrome", 3, wire, caps=False)
            for x in (-0.16, 0.16):
                p.tube([(x, -0.1, 0.03), (x, -0.105, 0.0012), (x, -0.08, 0.0012)], 0.0022, "chrome", 3, wire, caps=False)
                p.tube([(x, 0.1, 0.03), (x, 0.105, 0.0012), (x, 0.08, 0.0012)], 0.0022, "chrome", 3, wire, caps=False)
            for i in range(6):
                with at(p, (-0.108 + 0.105 * (i % 3), -0.055 + 0.112 * (i // 3), 0.0333), float(rng.uniform(-30, 30))), at(p, pitch=-90):
                    biscuit(p, ("tree", "star", "man", "star", "man", "tree")[i], 0.045, ice[(2, 0, 0, 1, 0, 2)[i]], ("#c02a2a", "#2050a0", "#c02a2a", "#e0d8c0", "#20803a", "#d8a020")[i], i + 9)
            for _ in range(4):
                crumb(p, float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.1, 0.1)), 0.0012, rng)
        with at(p, (2.61, 6.915, 0.003), -8), at(p, pitch=-90):  # the one she was at: iced down to its belt
            biscuit(p, "man", 0.052)
            p.poly([(0.052 * x * 0.84, -0.0082, 0.052 * z * 0.84) for x, z in smoothed(((-0.34, 0.02), (-0.1, -0.1), (0.12, 0.06), (0.3, -0.02), (0.84, 0.08), (0.8, 0.34), (0.3, 0.37), (0.34, 0.77), (0, 1.02), (-0.34, 0.77), (-0.3, 0.37), (-0.8, 0.34), (-0.84, 0.08)))], "glaze", srgb(ice[0], "glaze"))
        with at(p, (2.70, 6.90, 0.0045), 118):  # her knife, blunt and round at its end, icing on its blade
            loft(p, [(-0.095, 0, 0.0035), (-0.088, 0, 0.004), (-0.05, 0, 0.0045), (-0.01, 0, 0.0045), (0.0, 0, 0.0045)], [0.004, 0.0072, 0.0088, 0.0068, 0.0055], [0.006, 0.0085, 0.0098, 0.009, 0.007], "oak", (0.3, 0.22, 0.16, 0), sides=10)
            loft(p, [(-0.002, 0, 0.0045), (0.006, 0, 0.0043), (0.02, 0, 0.0037), (0.075, 0, 0.0012), (0.094, 0, 0.0009), (0.1, 0, 0.0009)], [0.0035, 0.0045, 0.0082, 0.0086, 0.0068, 0.002], [0.003, 0.002, 0.0012, 0.001, 0.0009, 0.0006], "chrome", PLAIN)
            pad(p, (0.05, -0.0085, 0.0012), (0.096, 0.0065, 0.0052), 0.0024, "glaze", srgb(ice[0], "glaze"), 0.0008, 3, "b", 0.0012, 3, k=1)
        for x, y, r, hue, c in ((2.48, 6.885, 0.052, "#34507a", 0), (2.775, 6.955, 0.04, "#d8c890", 1), (2.86, 6.90, 0.04, "#7a9a6a", 2)):  # three bowls of icing, a run of it down the side of one
            with at(p, (x, y, 0)):
                p.lathe([(r * 0.54, 0), (r * 0.54, r * 0.09), (r * 0.78, r * 0.27), (r * 0.94, r * 0.57), (r * 1.01, r * 0.93), (r * 0.97, r * 0.975), (r * 0.9, r * 0.74), (r * 0.84, r * 0.55)], "glaze", 20, tint=srgb(hue, "glaze"))
                a_ = np.arange(20) / 20 * 2 * math.pi  # stirred: a swirl, and where it climbed the side
                swirl = [np.c_[r * k * np.cos(a_), r * k * np.sin(a_), r * (h + b * np.sin(a_ * 2 + k * 9))] for k, h, b in ((0.9, 0.66, 0.05), (0.82, 0.575, 0.02), (0.45, 0.57, 0.02))]
                loops(p, swirl, "glaze", srgb(ice[c], "glaze"), cap=True)
                if c != 1:
                    loft(p, [(-0.2 * r, 0, r * 0.6), (r * 0.35, 0.1 * r, r * 0.86), (r * 0.92, 0.25 * r, r * 1.1), (r * 1.6, 0.42 * r, r * 1.5), (r * 2.05, 0.53 * r, r * 1.72), (r * 2.13, 0.55 * r, r * 1.75)], [0.0032, 0.0023, 0.0022, 0.0038, 0.0048, 0.0018], [0.003, 0.0022, 0.0021, 0.0018, 0.0017, 0.001], "chrome", PLAIN)
        spill(p, blob(2.435, 6.868, 0.009, 4, 18), 0.0016, "glaze", srgb(ice[0], "glaze"))
        with at(p, (3.06, 7.29, 0), -12):  # flour, the sack rolled down and slack
            k: Tint = ink("#d8ccb0")
            wall = lambda w, d, z, s: np.array([(x_ * w + 0.004 * math.sin(i * 2.3 + s), y_ * d + 0.004 * math.sin(i * 1.7 + s * 2), z + 0.003 * math.sin(i * 1.9 + s)) for i, (x_, y_) in enumerate(oblong(-1, -1, 1, 1, 0.22, 1))])
            loops(p, [wall(0.056, 0.036, 0.001, 0), wall(0.062, 0.043, 0.08, 1), wall(0.058, 0.038, 0.155, 3), wall(0.066, 0.046, 0.158, 3), wall(0.066, 0.046, 0.18, 4), wall(0.06, 0.04, 0.186, 4), wall(0.055, 0.035, 0.15, 5)], "paper", [k, dim(k, 1.04), dim(k, 0.9), dim(k, 0.8), dim(k, 0.95), k, dim(k, 0.7)])
            level(p, -0.05, -0.032, 0.05, 0.032, 0.16, "trim", FLOUR)
            covered(p, "wares", "flour", 0.1, 0.13, lambda u, v: np.c_[(u - 0.5) * (0.1 + 0.012 * np.sin(v * 3)), -0.0402 - 0.0075 * np.sin(v * 2.6 + 0.3) - 0.0035 * np.cos((u - 0.5) * 3), 0.012 + 0.135 * v], 3, 4)
        with at(p, (2.44, 7.345, 0), -7):  # breakfast has not been put away
            w, d, h = 0.095, 0.032, 0.27
            p.box((-w, -d, 0), (w, d, h), "paper", ink("#c8481c"), skip="bf")
            covered(p, "wares", "cereal", 2 * w, h, lambda u, v: np.c_[(u * 2 - 1) * w, -d - 0.003 * np.sin(u * math.pi) * np.sin(v * math.pi), v * h], 4, 4)
            for s in (-1, 1):  # its top, opened with more haste than care
                p.poly([(-w, s * d, h), (w, s * d, h), (w * 0.96, s * (d + 0.012), h + 0.026), (-w * 0.97, s * (d + 0.016), h + 0.022)][::s], "paper", ink("#8a857a"))
                p.poly([(-w, s * d, h), (w, s * d, h), (w * 0.96, s * (d + 0.012), h + 0.026), (-w * 0.97, s * (d + 0.016), h + 0.022)][::-s], "paper", ink("#d8902c"))
            level(p, -w * 0.96, -d * 0.9, w * 0.96, d * 0.9, h - 0.004, "paper", ink("#3a342c"))
        with at(p, (3.32, 6.93, 0.0268), -38), at(p, (0, 0, 0), roll=90):  # the pin, turned from one piece of beech with a rod through it
            p.lathe([(0.0004, -0.204), (0.0075, -0.2025), (0.0115, -0.197), (0.0142, -0.18), (0.0128, -0.158), (0.0088, -0.144), (0.0088, -0.137), (0.0068, -0.1365), (0.0068, -0.1335), (0.021, -0.133), (0.0255, -0.129), (0.0265, -0.122),
                     (0.0265, 0.122), (0.0255, 0.129), (0.021, 0.133), (0.0068, 0.1335), (0.0068, 0.1365), (0.0088, 0.137), (0.0088, 0.144), (0.0128, 0.158), (0.0142, 0.18), (0.0115, 0.197), (0.0075, 0.2025), (0.0004, 0.204)], "oak", 15, tint=(0.58, 0.5, 0.42, 0))
        for i in range(12):  # sprinkles that rolled
            x, y = float(rng.uniform(2.5, 2.86)), float(rng.uniform(6.84, 6.99))
            with at(p, (x, y, 0.0016), 70 * i):
                level(p, 0, 0, 0.0045, 0.0018, 0.0002, "plastic", srgb(("#c02a2a", "#20803a", "#d8a020", "#2050a0")[i % 4], "plastic"))
        for x, y, kind, r, yaw in ((3.17, 6.86, "star", 0.034, 20), (2.24, 6.88, "tree", 0.036, -14)):  # what she cut them with
            with at(p, (x, y, 0.0005), yaw):
                cutter(p, kind, r)
    # One of the four chairs, pushed up to the counter; two small feet in flour on its seat, a hand on the cupboard
    with at(p, (2.25, 6.5, 0), 171):  # clear of the oven's door
        dinette(p, mended=True)
        a.solid_circle((0, 0), 0.19, 0.95)
        first = mark(p)
        for x, y, yaw in ((-0.05, 0.02, 186), (0.052, -0.012, 171)):
            with at(p, (x, y, 0.0), yaw, scale=(0.62, 0.62, 1)):
                spill(p, [(-0.03, 0.0), (0.03, -0.005), (0.043, 0.05), (0.038, 0.095), (0.006, 0.11), (-0.03, 0.1), (-0.042, 0.05)], 0, "trim", (0.4, 0.33, 0.29, 0))
                spill(p, [(-0.027, -0.09), (-0.012, -0.112), (0.012, -0.112), (0.027, -0.09), (0.025, -0.03), (-0.025, -0.03)], 0, "trim", (0.4, 0.33, 0.29, 0))
                for t, x_ in enumerate((-0.034, -0.016, 0.002, 0.018, 0.033)):
                    disc(p, (x_, 0.128 - 0.004 * abs(t - 1.2) ** 1.6, 0), 0.0085 + 0.003 * (t == 0), "trim", (0.36, 0.29, 0.25, 0), 5)
        q = since(p, first)
        lift = seat_height(q[:, 0], q[:, 1]) + 0.0012
        n = 0
        for i in range(first[1], len(p.verts)):
            m = len(p.verts[i])
            p.verts[i] = p.verts[i] + np.outer(lift[n : n + m], (0, 0, 1))
            n += m


def crumb(p: Mesh, x: float, y: float, z: float, rng: np.random.Generator) -> None:
    r, t = float(rng.uniform(0.0015, 0.0034)), float(rng.uniform(0, 6))
    o = [(x + r * math.cos(t + k * 2.09), y + r * math.sin(t + k * 2.09), z) for k in range(3)]
    p.add(np.array([*o, (x, y, z + r * 1.1)]), [(0, 1, 3), (1, 2, 3), (2, 0, 3)], "paint", srgb("#8a5628"))


SHAPES: dict[str, tuple[tuple[float, float], ...]] = {
    "star": tuple((q * math.cos(t), q * math.sin(t)) for i in range(10) for q, t in [(1.0 if i % 2 == 0 else 0.52, math.pi / 2 + i * math.pi / 5)]),
    "tree": ((-0.2, -1), (0.2, -1), (0.2, -0.65), (0.8, -0.65), (0.4, -0.1), (0.6, -0.1), (0, 1), (-0.6, -0.1), (-0.4, -0.1), (-0.8, -0.65), (-0.2, -0.65)),
    "man": ((-0.55, -0.95), (-0.15, -1), (0, -0.45), (0.15, -1), (0.55, -0.95), (0.35, -0.1), (0.8, 0.05), (0.75, 0.35), (0.3, 0.35), (0.32, 0.75), (0, 1), (-0.32, 0.75), (-0.3, 0.35), (-0.75, 0.35), (-0.8, 0.05), (-0.35, -0.1)),
    "round": tuple((0.85 * math.cos(t), 0.85 * math.sin(t)) for t in np.arange(11) * 2 * math.pi / 11),
}


def biscuit(p: Mesh, kind: str, r: float, ice: str = "", dots: str = "", seed: int = 0) -> None:
    """Upright, its back at y 0; lay it down with pitch -90. Risen a little, its corners run together in the oven, browner at its rim. ice: its colour, none if it still waits."""
    rng = np.random.default_rng(seed)
    o = smoothed(np.array(SHAPES[kind]) * r * (1 + rng.normal(0, 0.03, (len(SHAPES[kind]), 1))), 2 if kind == "star" and ice else 1, 0.24)
    dough = srgb("#a8703a")
    d = np.roll(o, -1, 0) - np.roll(o, 1, 0)
    out = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    face = lambda g, y: np.c_[(o - out * r * g)[:, 0], np.full(len(o), y), (o - out * r * g)[:, 1]]
    loops(p, [face(0.02, 0), face(0.0, -0.0025), face(0.1, -0.0065)], "paint", [dim(dough, 0.55), dim(dough, 0.72), dough], cap=True)
    if ice:
        c = srgb(ice, "glaze")
        p.poly(face(0.17, -0.0073), "glaze", c)
    if dots:
        for x, z in ((0, 0.42), (-0.28, -0.3), (0.28, -0.3)):
            disc_front(p, r * x, -0.0081, r * z, 0.0028, srgb(dots, "plastic"), 8, "plastic")


def cutter(p: Mesh, kind: str, r: float) -> None:
    """A strip of tin bent into a shape, open above and below."""
    o = np.array(SHAPES[kind]) * r
    ring_ = lambda k, z: raise_(o * k, z)
    loops(p, [ring_(1, 0), ring_(0.985, 0.021), ring_(0.95, 0)], "chrome", (0.44, 0.43, 0.41, 0), smooth=False)


def by_the_sink(a: Asset) -> None:
    p = a.near
    # The rack for the bottles: four stand on their heads, a ring and its teat lie by
    with at(p, (1.045, 7.08, HIGH), 4):
        t = srgb("#b8c4c0", "plastic")
        tray = lambda g, z: raise_(oblong(-0.155 + g, -0.205 + g, 0.155 - g, 0.205 - g, 0.022, 2), z)
        loops(p, [tray(0.006, 0), tray(0, 0.006), tray(-0.004, 0.034), tray(0.002, 0.036), tray(0.008, 0.012), tray(0.014, 0.0095)], "plastic", t, cap=True)
        for i in range(6):  # ribs that keep things out of the wet
            level(p, -0.125, -0.17 + 0.03 * i, 0.125, -0.162 + 0.03 * i, 0.0115, "plastic", dim(t, 1.15))
        for i, (x, y, hue) in enumerate(((-0.085, 0.13, "#d88a9a"), (0.0, 0.14, "#6a9ac0"), (0.085, 0.12, "#d8b84a"), (-0.03, 0.045, "#6a9ac0"))):
            with at(p, (x, y, 0.0117), 25 * i):  # each on its mouth, the thread round it, milk glass to look through
                hazy, dye = (0.78, 0.81, 0.82, 0), srgb(hue, "plastic")
                p.lathe([(0.0195, 0), (0.0208, 0.008), (0.0195, 0.018), (0.0285, 0.034), (0.03, 0.046), (0.0282, 0.08), (0.03, 0.12), (0.0285, 0.133), (0.024, 0.1375), (0.0005, 0.138)], "plastic", 15, tint=hazy)
                for k in range(5):  # ounces
                    quad(p, -0.008, 0.05 + 0.014 * k, -0.001 + 0.005 * (k % 2), 0.0514 + 0.014 * k, "plastic", dye, -0.0305 + 0.0016 * (0 < k < 4))
        for x, y, hue in ((0.07, 0.03, "#d88a9a"), (0.095, -0.05, "#6a9ac0"), (0.04, -0.06, "#d8b84a")):  # rings to screw on, the teat stuck up through each
            p.lathe([(0.0235, 0.0117), (0.0245, 0.013), (0.0245, 0.024), (0.022, 0.027), (0.015, 0.0275)], "plastic", 14, (x, y, 0), srgb(hue, "plastic"))
            p.lathe([(0.0165, 0.0272), (0.014, 0.032), (0.0085, 0.038), (0.0068, 0.047), (0.0072, 0.053), (0.005, 0.058), (0.0004, 0.0595)], "plastic", 10, (x, y, 0), srgb("#b88a50", "plastic"))
        for i, r in enumerate((0.105, 0.085)):  # and two plates, a small one in front
            with at(p, (-0.085 + 0.045 * i, -0.09, r + 0.0095), 90, pitch=77):
                n = srgb("#c8c2b0" if i else "#d0ccc0", "glaze")
                p.lathe([(0.0005, 0), (r * 0.6, 0), (r, 0.0145), (r * 0.985, 0.0172), (r * 0.64, 0.0055), (0.0005, 0.005)], "glaze", 20, tint=n)
                p.lathe([(r * 0.93, 0.0163), (r * 0.88, 0.0148)], "glaze", 20, tint=srgb("#7a3a2c" if i else "#34507a", "glaze"))
    # In the left bowl what the dough was made in; at the tap a brush, soap, a cloth over the edge
    with at(p, (1.49, 7.05, HIGH - 0.17)):
        p.lathe([(0.055, 0), (0.08, 0.018), (0.102, 0.048), (0.119, 0.083), (0.126, 0.1), (0.131, 0.104), (0.13, 0.109), (0.124, 0.11), (0.119, 0.106), (0.106, 0.075), (0.088, 0.045)], "glaze", 28, tint=srgb("#b8a878", "glaze"))
        for z in (0.076, 0.088):  # two rings round it
            k = 0.1125 + (z - 0.076) * 0.45
            p.lathe([(k + 0.0032, z - 0.003), (k + 0.0052, z + 0.003)], "glaze", 28, tint=srgb("#5a3a22", "glaze"))
        disc(p, (0, 0, 0.055), 0.0975, "glaze", (0.3, 0.31, 0.3, 0), 28)
        p.poly([(x, y, 0.0555) for x, y in blob(0.02, -0.02, 0.05, 5, 26)], "trim", (0.4, 0.4, 0.37, 0))
        p.tube([(-0.02, 0.0, 0.06), (0.06, 0.0265, 0.1225), (0.13, 0.0495, 0.1765), (0.174, 0.064, 0.2104), (0.1785, 0.0655, 0.2139), (0.18, 0.066, 0.215)], [0.008, 0.006, 0.0062, 0.0078, 0.006, 0.002], "oak", 12, (0.42, 0.32, 0.24, 0))
    with at(p, (1.955, 7.335, HIGH + 0.0095)):
        green = srgb("#3a8a4a", "plastic")
        p.lathe([(0.026, 0), (0.0288, 0.006), (0.0285, 0.03), (0.0272, 0.06), (0.0285, 0.092), (0.0275, 0.108), (0.0185, 0.126), (0.0116, 0.136), (0.0115, 0.144)], "plastic", 20, tint=green)
        p.lathe([(0.0115, 0.143), (0.0153, 0.1435), (0.015, 0.1555), (0.0075, 0.1588), (0.0045, 0.1722), (0.0005, 0.1728)], "plastic", 14, tint=srgb("#d8d4c4", "plastic"))
        p.lathe([(0.0289, 0.027), (0.0277, 0.06), (0.0289, 0.095)], "paper", 20, tint=ink("#d8d8c0"))
        with at(p, (0, 0, 0), 8):
            round_the(p, 0.0286, lambda: write(p, "LEMON", 0, 0.062, 0.0095, ink("#2a6a3a"), 0, 0.17, middle=True))
            for q in (0.045, 0.052):
                quad(p, -0.013, q, 0.013, q + 0.0025, "paper", ink("#8a9a60"), -0.0287)
            disc_front(p, 0, -0.0292, 0.083, 0.0068, ink("#c8a020"), 16, "paper")
    # A cloth over the front of the right bowl, still wet: it lies on rim and counter, and hangs at both ends
    way = np.array([(6.952, HIGH - 0.13), (6.95, HIGH - 0.09), (6.945, HIGH - 0.045), (6.936, HIGH - 0.005), (6.924, HIGH + 0.0125), (6.886, HIGH + 0.0125), (6.868, HIGH + 0.0035), (6.835, HIGH + 0.0035), (6.803, HIGH + 0.0045), (6.79, HIGH - 0.004),
                    (6.787, HIGH - 0.045), (6.787, HIGH - 0.085), (6.787, HIGH - 0.125), (6.787, HIGH - 0.165)])
    m = len(way) - 1

    def begin(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        k = np.arange(m + 1)
        y, z = np.interp(v * m, k, way[:, 0]), np.interp(v * m, k, way[:, 1])
        return np.c_[2.075 - 0.17 * u + 0.012 * np.sin(v * 4), y - 0.006 * (1 + np.sin(u * 9 + 1)) * (v * m > 9.5), z]

    let_fall(p, begin, 6, m, "cloth_plain", hue=lambda i, j: srgb("#9a3a34", "cloth_plain") if i in (1, 4) or j in (1, 11) else srgb("#c0b8a0", "cloth_plain"), pins=lambda u, v: np.abs(v * m - 6.5) < 3.2, thick=0.004, stiff=0.12, seconds=1.1, wall=None, slack=1.02, seed=2)
    p.lathe([(0.041, 0.0004), (0.0365, 0.0006)], "glaze", 17, (2.29, 6.875, HIGH), srgb("#94815f", "glaze"))  # a cup stood there
    # On the sill: one candle for the window, a stone of an avocado that will never sprout, a snowman of clay
    with on(p, "N", 1.70, BACK):
        with at(p, (0.0, 0.03, 1.053)):
            cream = srgb("#d8cba8", "plastic")
            p.lathe([(0.037, 0), (0.034, 0.0085), (0.0135, 0.0135), (0.0125, 0.021), (0.009, 0.0235), (0.009, 0.112), (0.0098, 0.114), (0.0098, 0.127)], "plastic", 18, tint=cream)
            a.bulb("c7", "white", (0, 0, 0.127), (0, 0, 1), string=46)
            with at(p, (-0.72, -0.03, 0.067)):  # along the sill, off its end, up into the socket beside the window
                end = plugged(p, True, "#d8cba8")
            cable(p, [(-0.034, 0, 0.005), (-0.14, -0.022, 0.004), (-0.3, -0.056, 0.004), (-0.46, -0.066, 0.004), (-0.6, -0.072, 0.004), (-0.648, -0.071, 0.003), (-0.668, -0.068, -0.03), (-0.7, -0.058, -0.045), (-0.7185, -0.051, -0.01), tuple(np.linalg.solve(p.frames[-1], [*end, 1])[:3])], 0.002, cream, 5, 5)
        with at(p, (0.3, 0.03, 1.053)):
            glass(p, 0.075)
            p.lathe([(0.0005, 0.049), (0.013, 0.054), (0.0205, 0.064), (0.0215, 0.075), (0.0185, 0.09), (0.0095, 0.101), (0.0005, 0.1055)], "oak", 16, tint=(0.4, 0.28, 0.2, 0))
            for q in (0.4, 2.5, 4.6):
                p.tube([(0.018 * math.cos(q), 0.018 * math.sin(q), 0.08), (0.042 * math.cos(q), 0.042 * math.sin(q), 0.084)], 0.0011, "oak", 6)
        with at(p, (-0.32, 0.03, 1.053), 15):
            p.lathe([(0.016, 0.0), (0.0235, 0.008), (0.0252, 0.021), (0.0205, 0.0345), (0.0125, 0.0405), (0.0158, 0.046), (0.0172, 0.0545), (0.0135, 0.0645), (0.0005, 0.069)], "trim", 16, tint=ENAMEL)  # rolled in two palms, thumbed together
            p.lathe([(0.0205, 0.0655), (0.0205, 0.0675), (0.0118, 0.0682), (0.0126, 0.0855), (0.0005, 0.0872)], "paint", 14, (0.002, 0, 0), BLACK)
            p.lathe([(0.0121, 0.0692), (0.0121, 0.0728)], "paint", 14, (0.002, 0, 0), srgb("#a02420"))
            p.tube([(0.003, -0.0145, 0.0555), (0.0035, -0.023, 0.0547), (0.0042, -0.031, 0.0535)], [0.0032, 0.0021, 0.0004], "paint", 8, srgb("#c86a18"), caps=False)
            for x, z, r in ((-0.0045, 0.0605, 0.0017), (0.0085, 0.0602, 0.0017), (0.0, 0.031, 0.0019), (0.0, 0.02, 0.0019)):
                y = -math.sqrt((0.0166 if z > 0.05 else 0.0225 if z > 0.025 else 0.0252) ** 2 - x * x)
                ball(p, (x, y, z), r, "paint", BLACK, 6, 3)
        with at(p, (0, -0.062, 0)):
            p.tube([(-0.63, 0, 2.085), (0.63, 0, 2.085)], 0.006, "chrome", 9, BRASS_C, caps=False)
            gingham(p, -0.62, 0.62, 1.81, 2.09, 1.45, 0.056, 0.165, seed=3)
    # Over it on the soffit, the clock, eight minutes to
    with on(p, "N", 1.70, BACK - WALLS - 0.03, 2.27):
        wall_clock(p)


def wall_clock(p: Mesh) -> None:
    """Round, a rim of wood, a dial gone cream, a glass one only sees by its edge."""
    n, r = 32, 0.125
    t = np.arange(n) / n * 2 * math.pi
    turned = lambda k, y: np.c_[r * k * np.cos(t), np.full(n, y), r * k * np.sin(t)]
    loops(p, [turned(1.14, 0), turned(1.12, -0.02), turned(1.04, -0.028), turned(0.96, -0.016)], "walnut", (0.8, 0.6, 0.45, 0))
    with at(p, (0, -0.0135, 0)):
        clock_face(p, r * 0.93, 11, 52, "#d8d0b4")


def by_the_stove(a: Asset) -> None:
    p = a.near
    hot = HIGH + 0.006 + 0.0118 + 0.0056
    with on(p, "E", RIGHT, 0):
        y = -(STOVE[0] + STOVE[1]) / 2
        with at(p, (y - 0.18, -0.48, hot), 0):  # cocoa with a skin on it, the spoon left standing
            r, t = 0.092, srgb("#7a2420", "enamel")
            p.lathe([(r * 0.9, 0), (r * 0.975, 0.005), (r, 0.016), (r, 0.092), (r + 0.004, 0.0955), (r + 0.001, 0.0998), (r - 0.0035, 0.0965), (r - 0.003, 0.05)], "enamel", 28, tint=t)
            wet = srgb("#4a2814", "glaze")
            a_ = np.arange(28) / 28 * 2 * math.pi
            ring_ = lambda g, zz: np.c_[g * np.cos(a_), g * np.sin(a_), np.full(28, zz)]
            loops(p, [ring_(r - 0.0032, 0.064), ring_(r - 0.007, 0.062)], "glaze", [dim(wet, 1.5), wet], cap=True)
            p.poly([(q[0], q[1], 0.0625) for q in blob(0.012, -0.008, 0.055, 3, 28)], "paint", srgb("#6a4028"))
            for k in range(3):  # the skin has wrinkled where the spoon pushed it
                p.tube(bend([(-0.03 + 0.016 * k, 0.03 - 0.02 * k, 0.0626), (0.002 + 0.012 * k, 0.026 - 0.018 * k, 0.0634), (0.036 + 0.004 * k, 0.012 - 0.012 * k, 0.0626)], 3), 0.0011, "paint", 4, srgb("#7a4c30"), caps=False)
            for s in (-1, 1):  # the two rivets of its handle
                with aimed(p, (-r + 0.001, 0.0075 * s, 0.08), (-1, 0, 0)):
                    p.lathe([(0.0045, 0), (0.0042, 0.0018), (0.0004, 0.0026)], "chrome", 10)
            loft(p, [(-r + 0.002, 0.0, 0.08), (-r - 0.012, -0.006, 0.0815), (-r - 0.045, -0.026, 0.0905), (-r - 0.09, -0.054, 0.098), (-r - 0.15, -0.092, 0.1005), (-r - 0.176, -0.1085, 0.1002), (-r - 0.18, -0.111, 0.1)], [0.0125, 0.0085, 0.0082, 0.0118, 0.0128, 0.0095, 0.004], [0.004, 0.006, 0.0105, 0.0145, 0.0145, 0.011, 0.005], "plastic", BLACK, sides=12)
            p.tube([(0.02, -0.01, 0.055), (0.06, 0.0245, 0.0875), (0.12, 0.0762, 0.1377), (0.1497, 0.1006, 0.1652), (0.1535, 0.1038, 0.1687), (0.155, 0.105, 0.17)], [0.0075, 0.006, 0.0065, 0.008, 0.0062, 0.002], "oak", 12, (0.42, 0.32, 0.24, 0))
        with at(p, (y + 0.18, -0.21, hot), 20):  # the kettle, blue at its foot from the heat
            t = srgb("#c8bfa4", "enamel")
            first = mark(p)
            p.lathe([(0.076, 0), (0.0875, 0.009), (0.0932, 0.027), (0.0915, 0.053), (0.082, 0.077), (0.0655, 0.097), (0.0475, 0.1085), (0.0475, 0.1115)], "enamel", 26, tint=t)
            p.lathe([(0.0488, 0.111), (0.046, 0.1155), (0.03, 0.122), (0.0065, 0.127), (0.0066, 0.132), (0.0122, 0.137), (0.0105, 0.1448), (0.0004, 0.148)], "enamel", 20, tint=t)
            age(p, first, lambda x_, y_, z_: 1 - np.outer(np.clip(0.03 - z_, 0, 0.03) / 0.03, (0.5, 0.52, 0.4)))
            p.tube(bend([(0.07, 0, 0.045), (0.1, 0, 0.064), (0.12, 0, 0.096), (0.137, 0, 0.113), (0.143, 0, 0.1155)], 2), [0.02, 0.0185, 0.0148, 0.0122, 0.0106, 0.0098, 0.0092, 0.0088, 0.0092], "enamel", 12, t, caps=False)
            with aimed(p, (0.143, 0, 0.1155), (0.92, 0, 0.38)):
                p.lathe([(0.0092, 0), (0.0088, 0.0012), (0.0076, 0.0008), (0.0072, -0.006), (0.0004, -0.0065)], "enamel", 12, tint=dim(t, 0.6))
            for s in (-1, 1):  # the lugs its handle swings in
                pad(p, (s * 0.063 - 0.005, -0.008, 0.086), (s * 0.063 + 0.005, 0.008, 0.108), 0.004, "enamel", t, k=1, n=1)
            hoop = bend([(-0.063, 0, 0.096), (-0.068, 0, 0.15), (-0.038, 0, 0.186), (0.038, 0, 0.186), (0.068, 0, 0.15), (0.063, 0, 0.096)], 4)
            p.tube([*hoop[:6], *hoop[15:]], 0.0031, "chrome", 6, caps=False)
            p.tube(hoop[5:16], [0.005, 0.0082, 0.0092, 0.0094, 0.009, 0.0092, 0.009, 0.0094, 0.0092, 0.0082, 0.005], "oak", 10, PINE)
        # A towel over the oven's bar, longer in front
        bar, over = -0.645 - 0.028 - 0.045, 0.757
        front, back = 0.36, 0.2
        total = front + back + 0.03

        def fold_(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # v 0 at the hem in front, up, over, and down behind
            s = v * total
            up = s < front
            down = s > front + 0.03
            q = np.clip((s - front) / 0.03, 0, 1) * math.pi
            yy = np.where(up, bar - 0.0125, np.where(down, bar + 0.0125, bar - 0.0125 * np.cos(q)))
            zz = np.where(up, over - (front - s), np.where(down, over - (s - front - 0.03), over + 0.0125 * np.sin(q)))
            x = y + 0.03 + (u - 0.5) * (0.205 - 0.02 * np.sin(v * 3)) + 0.012 * (0.5 - v)
            return np.c_[x, yy - (0.005 + 0.007 * np.clip(over - zz, 0, 0.3) / 0.3) * np.sin(u * 13 + 1) * up, zz]

        dye = {k: srgb(h, "cloth_plain") for k, h in (("g", "#c0b89c"), ("r", "#8e2a28"), ("n", "#2f5a3a"))}
        rows = 17
        let_fall(p, fold_, 6, rows, "cloth_plain", hue=lambda i, j: dye["r"] if j in (1, 4) else dye["n"] if j == 2 else dye["g"], pins=lambda u, v: np.abs(v * total - front - 0.015) < 0.026, thick=0.005, wall=-0.645 - 0.031, slack=1.04, seconds=1.2, stiff=0.18, seed=5)
        # Beside it a crock of spoons, the tin the cocoa came in, two mugs that were not used
        with at(p, (-5.60, -0.2, HIGH)):
            p.lathe([(0.054, 0), (0.059, 0.006), (0.0625, 0.055), (0.0605, 0.1), (0.0575, 0.126), (0.0645, 0.1385), (0.064, 0.148), (0.0555, 0.1505), (0.052, 0.1)], "glaze", 22, tint=srgb("#8a7650", "glaze"))
            p.lathe([(0.0632, 0.052), (0.063, 0.074)], "glaze", 22, tint=srgb("#34507a", "glaze"))
            disc(p, (0, 0, 0.1), 0.0525, "plastic", dim(BLACK, 0.6), 22)
            for i, (q, h) in enumerate(((0.3, 0.3), (1.6, 0.27), (2.9, 0.31), (4.2, 0.26), (5.3, 0.29))):
                hue = ("oak", (0.5, 0.4, 0.3, 0)) if i != 2 else ("plastic", BLACK)
                with at(p, (0.012 * math.cos(q), 0.012 * math.sin(q), 0.045), math.degrees(q), roll=11), at(p, (0, 0, 0), 60 + 50 * i):
                    p.tube([(0, 0, 0), (0, 0, h * 0.5), (0, 0, h - 0.085)], [0.0055, 0.0048, 0.005], hue[0], 7, dim(hue[1], 0.95), caps=False)
                    with at(p, (0, 0, h - 0.095), scale=(1, 0.42, 1)):  # a bowl, or a flat blade with a slot
                        w = 0.0215 if i != 2 else 0.027
                        p.lathe([(0.005, 0), (0.0065, 0.012), (w * 0.72, 0.024), (w, 0.042), (w * 0.94, 0.06), (w * 0.6, 0.074), (0.0005, 0.079)], hue[0], 12, tint=hue[1])
                    if i in (0, 3):
                        p.poly([(0.0135 * math.cos(k), -0.0094, h - 0.053 + 0.022 * math.sin(k)) for k in np.arange(10) / 10 * 2 * math.pi], hue[0], dim(hue[1], 0.7))
        with at(p, (-5.62, -0.41, HIGH), -15):
            p.lathe([(0.0425, 0), (0.0425, 0.1295), (0.0452, 0.1298), (0.046, 0.1445), (0.0445, 0.1466), (0.0428, 0.1448), (0.0005, 0.145)], "enamel", 24, tint=srgb("#4a2414", "enamel"))
            p.lathe([(0.0429, 0.03), (0.0429, 0.105)], "paper", 24, tint=ink("#c8a050"))
            round_the(p, 0.0433, lambda: write(p, "COCOA", 0, 0.058, 0.014, ink("#4a2414"), 0, 0.2, middle=True))
        for i, (y0, x0, r, tall) in enumerate(((-6.61, -0.15, 0.07, 0.2), (-6.75, -0.17, 0.06, 0.165))):  # jars for sugar and tea
            t = srgb("#a89464", "glaze")
            p.lathe([(r * 0.95, 0), (r, 0.006), (r, tall * 0.92), (r * 0.94, tall), (r * 1.05, tall + 0.002), (r * 1.05, tall + 0.012), (r * 0.6, tall + 0.029), (0.0125, tall + 0.037), (0.0165, tall + 0.0455), (0.0192, tall + 0.054), (0.0125, tall + 0.0632), (0.0005, tall + 0.065)], "glaze", 22, (y0, x0, HIGH), t)
            for zz in (0.84,):
                p.lathe([(r + 0.0006, tall * zz), (r + 0.0006, tall * zz + 0.006)], "glaze", 22, (y0, x0, HIGH), srgb("#5a3218", "glaze"))
            for hue, half, low, high in (("#5f6a30", 0.42, lambda u: -0.5 + 0 * u, lambda u: -0.42 + 0.03 * np.cos(u * 40)), ("#c8b48c", 0.13, lambda u: -0.45 + 0 * u, lambda u: 0.2 + 0 * u), ("#a8461c", 0.62, lambda u: 0.13 + 0.05 * (1 - (u / 0.62) ** 2), lambda u: 0.13 + 0.46 * np.sqrt(np.clip(1 - (u / 0.62) ** 2, 0, 1)))):  # a mushroom each: grass, stalk, cap, laid round the jar
                u = np.linspace(-half, half, 9 if half > 0.3 else 3)
                x_, k = r * 0.6 * u, 0.0014 + 0.0004 * (hue == "#a8461c")
                d_ = x0 - np.sqrt(r * r - x_**2) - k
                z_ = [HIGH + tall * 0.5 + r * 0.6 * g(u) for g in (low, high)]
                m_ = len(u)
                p.add(np.vstack([np.c_[y0 + x_, d_, z_[0]], np.c_[y0 + x_, d_, z_[1]]]), [(q, q + 1, m_ + q + 1, m_ + q) for q in range(m_ - 1)], "glaze", srgb(hue, "glaze"))
    # The radio in the corner, its dial alight: carols, very low
    with at(p, (3.43, 7.15, HIGH), -45):
        soft(p, (-0.145, -0.045, 0.006), (0.145, 0.045, 0.165), 0.014, "walnut", (0.7, 0.6, 0.5, 0), "b")
        for x in (-0.11, 0.11):
            p.box((x - 0.012, -0.035, 0), (x + 0.012, 0.035, 0.008), "rubber", skip="tb")
        quad(p, -0.13, 0.02, 0.03, 0.15, "cloth_plain", srgb("#8a7450", "cloth_plain"), -0.0454)
        for i in range(6):
            p.box((-0.13, -0.0475, 0.028 + 0.021 * i), (0.03, -0.0454, 0.031 + 0.021 * i), "metal", srgb("#6a5838", "metal"), skip="klr")
        u = np.linspace(-1, 1, 5)  # the dial, brightest where its little bulb is
        p.add(np.array([(0.087 + 0.045 * k, -0.0458, z) for z in (0.095, 0.145) for k in u]), [(i, i + 1, 6 + i, 5 + i) for i in range(4)], "lit", np.array([glow("#ffb050", 0.75 * math.exp(-((k - 0.3) ** 2) * 1.2)) for _ in (0, 1) for k in u]))
        lines(p, 0.048, 0.127, 0.13, 2, 0.018, "#3a2010", -0.0464, 0.004)
        for k in range(8):
            quad(p, 0.05 + 0.0105 * k, 0.119, 0.0508 + 0.0105 * k, 0.126, "paper", ink("#3a2010"), -0.0464)
        quad(p, 0.074, 0.098, 0.0755, 0.142, "paint", srgb("#c02a20"), -0.047)
        for x in (0.062, 0.112):
            with at(p, (x, -0.045, 0.055), pitch=90):
                p.lathe([(0.0195, 0), (0.0192, 0.003), (0.0168, 0.0058), (0.0158, 0.0155), (0.0142, 0.0178), (0.0005, 0.0182)], "chrome", 20, tint=BRASS_C)
        p.tube([(0.12, 0.03, 0.16), (0.2, 0.03, 0.42)], 0.0018, "chrome", 7, caps=False)
        ball(p, (0.2, 0.03, 0.42), 0.0036, "chrome", PLAIN, 10, 6)
        a.sound("music", (0, -0.05, 0.1))
        back = p.world((0.05, 0.047, 0.03))
    with on(p, "E", RIGHT - 0.004, 6.93, 1.13):
        end = plugged(p, True, "#4a2c1c")
    flex(p, [back, (3.6, 7.2, HIGH + 0.012), (3.665, 7.06, HIGH + 0.005), (3.69, 6.95, HIGH + 0.05), end], "#4a2c1c")


# --- On the refrigerator
def shift_plan(p: Mesh, cast: Callable[[np.ndarray], np.ndarray]) -> None:
    """Four weeks from the ward, run off on a machine; her line is marked."""
    w, h = 0.2, 0.15
    lift = page(p, w, h, (0.95, 0.95, 0.9, 0), ((1, -1, 0.03),), 4, 4, belly=0.006, cast=cast)
    start = mark(p)
    write(p, "DEC   WARD 4", -w / 2 + 0.01, h / 2 - 0.018, 0.008, ink("#3a3a40"), -0.0005, 0.15)
    x0, step, z0, row = -w / 2 + 0.04, 0.0109, h / 2 - 0.028, 0.0175
    rule = lambda a, b, c, d, y=-0.0006: stroke(p, np.linspace((a, b), (c, d), 5), 0.0008, ink("#8a8a8a"), y, uneven=0)
    stroke(p, np.linspace((-w / 2 + 0.006, z0 - row * 2.5), (w / 2 - 0.005, z0 - row * 2.45), 6), row * 0.8, ink("#d8cc60"), -0.0003, 3, 0.08)
    for i in range(7):
        rule(-w / 2 + 0.005, z0 - row * i, w / 2 - 0.004, z0 - row * i)
    for i in range(0, 15, 2):
        rule(x0 + step * i, z0 - row * 6, x0 + step * i, z0)
    for j in range(6):
        quad(p, -w / 2 + 0.008, z0 - row * (j + 0.65), -w / 2 + 0.008 + 0.02 + 0.005 * (j * 5 % 3), z0 - row * (j + 0.4), "paper", ink("#5a5a5e"), -0.0008)
        for i in range(14):
            if (j == 2 and i in (0, 1, 2, 7, 8, 9)) or (j != 2 and (i * 3 + j * 5) % 7 == 0):
                write(p, "N", x0 + step * i + 0.0025, z0 - row * (j + 0.8), 0.0095, ink("#b01c1c" if j == 2 else "#4a4a50"), -0.001, 0.15)
    bent(p, start, lift)


def his_drawing(p: Mesh, w: float, h: float, cast: Callable[[np.ndarray], np.ndarray]) -> None:
    """What a child of ten months does with two crayons, one in each fist."""
    lift = page(p, w, h, (0.9, 0.86, 0.72, 0), ((-1, -1, 0.016), (1, -1, 0.03)), 3, 4, belly=0.008, cast=cast)
    start = mark(p)
    for k, (hue, c, d, s) in enumerate((("#7a2f8a", 3.1, 2.3, 0.0), ("#d86a18", 2.2, 3.4, 1.4))):
        t = np.linspace(0, 6.5, 23) + s
        q = np.c_[0.15 * (s > 0) + 0.6 * np.sin(c * t) * np.cos(0.4 * t), 0.62 * np.cos(d * t + s) * (0.6 + 0.4 * np.sin(0.7 * t))] * (w * 0.46, h * 0.46)
        stroke(p, q, 0.0032, ink(hue), -0.0004 - 0.0002 * k, k, 0.24, tone=0.16)
    bent(p, start, lift)


def letter(p: Mesh, ch: str, hue: str, k: float = 0.0058) -> None:
    """Of plastic, with a magnet in its back: its bars are as thick as a pencil. Middle of its foot at the origin."""
    t = srgb(hue, "plastic")
    round_ = {"O": 0, "C": 0, "S": 0, "3": 0, "B": 1, "D": 1, "P": 1, "R": 1}  # from which corner on its line is a bow
    line_ = lambda q: [*q[: round_[ch]], *(tuple(c) for c in bend(q[round_[ch] :], 3))] if ch in round_ and len(q) > 3 else q
    for i, ((u0, v0), (u1, v1)) in enumerate(q for line in LETTERS[ch] for q in pairwise(line_(line))):
        a, b = np.array([u0 - 2, v0]) * k, np.array([u1 - 2, v1]) * k
        way = (b - a) / np.linalg.norm(b - a) * 0.0038
        n, y = np.array([-way[1], way[0]]), -0.0068 - 0.00012 * i
        o = [a - way - n, b + way - n, b + way + n, a - way + n]
        g = [a - way * 0.8 - n * 0.8, b + way * 0.8 - n * 0.8, b + way * 0.8 + n * 0.8, a - way * 0.8 + n * 0.8]
        v = np.array([(*q[:1], 0.0, q[1]) for q in o] + [(q[0], y, q[1]) for q in g])
        p.add(v, [(j * 4 + m, j * 4 + (m + 1) % 4, (j + 1) * 4 + (m + 1) % 4, (j + 1) * 4 + m) for j in range(1) for m in range(4)], "plastic", dim(t, 0.85), smooth=False)
        p.poly(v[4:], "plastic", dim(t, 1.05))


def on_the_fridge(a: Asset) -> None:
    p, rng = a.near, np.random.default_rng(17)
    door = lambda q: np.array(ALMOND[:3]) * tooth(q[:, 0], np.full(len(q), 6.69), q[:, 2] - FLOOR)
    with on(p, "N", 0.45, 6.6897):
        with at(p, (0.075, -0.0004, 1.535), roll=2.5):  # for her, where she looks first
            w, h, red = 0.2, 0.17, ink("#a81c26")
            lift = page(p, w, h, (0.98, 0.94, 0.82, 0), ((-1, -1, 0.02), (1, -1, 0.034)), belly=0.009, cast=door)
            first = mark(p)
            for i in range(7):
                stroke(p, np.linspace((-w / 2 + 0.001, -0.07 + 0.0205 * i), (w / 2 - 0.001, -0.07 + 0.0205 * i), 4), 0.0006, ink("#a8c0d0"), -0.0003, uneven=0)
            write(p, "MOM", 0.0, 0.033, 0.029, red, -0.0006, 0.11, 0.1, rng, middle=True)
            write(p, "WE SAVED", 0.0, -0.011, 0.0205, ink("#24407a"), -0.0006, 0.1, 0.13, rng, middle=True)
            write(p, "YOU SOME", -0.004, -0.0465, 0.0205, ink("#24407a"), -0.0006, 0.1, 0.13, rng, middle=True)
            write(p, "*", 0.068, -0.076, 0.017, red, -0.0006, 0.13)
            bent(p, first, lift)
        magnet(p, 0.072, -0.0017, 1.61, "#c02020")
        for kind, x, z, w, h, roll, out, belly, curls, hue in (  # some lie over others: out is how far their heads are from the door
            ("snowman", -0.17, 1.575, 0.12, 0.155, -3, 0.0004, 0.01, ((1, -1, 0.03), (-1, -1, 0.014)), "#d8a020"),
            ("crayon_tree", 0.262, 1.505, 0.112, 0.145, 4, 0.0004, 0.008, ((-1, -1, 0.03), (1, 1, 0.008)), "#c02020"),
            ("ladder", -0.15, 0.862, 0.17, 0.132, -4, 0.0004, 0.006, ((1, -1, 0.034),), "#2050a0"),
            ("family", -0.095, 1.015, 0.185, 0.136, 3, 0.0036, 0.012, ((-1, -1, 0.026), (1, -1, 0.012)), "#20803a"),
            ("night", 0.02, 0.6, 0.14, 0.105, -5, 0.0004, 0.006, ((-1, -1, 0.02),), "#d06020"),
        ):
            with at(p, (x, -out, z), roll=roll):
                page(p, w, h, PLAIN, curls, 4, 4, shows=kind, belly=belly, cast=door)
                magnet(p, 0.01 * math.sin(x * 40), -0.0014, h * 0.43, hue)
        with at(p, (0.09, -0.004, 0.685), roll=7):  # over a corner of hers
            his_drawing(p, 0.13, 0.1, door)
            magnet(p, 0.004, -0.0014, 0.041, "#7a2f7a")
        for i, (ch, x, z, hue, roll) in enumerate((("N", -0.16, 1.235, "#c02020", 4), ("O", -0.115, 1.24, "#2050a0", 0), ("E", -0.07, 1.232, "#7a2f7a", -8), ("L", -0.025, 1.238, "#20803a", 5), ("H", 0.09, 1.3, "#d06020", 24), ("W", 0.2, 1.225, "#2050a0", -170), ("3", 0.285, 1.27, "#c02020", 12), ("B", 0.22, 0.42, "#d8a020", 75), ("X", 0.12, 0.5, "#20803a", 20), ("Z", -0.1, 0.44, "#2050a0", -40))):
            with at(p, (x, -0.0003, z), roll=roll):  # high up a word, low down what the baby can reach
                letter(p, ch, hue)
        with at(p, (0.135, -0.0004, 1.055), roll=-1.2):
            shift_plan(p, door)
        magnet(p, 0.075, -0.0016, 1.12, "#2050a0"), magnet(p, 0.205, -0.0016, 1.118, "#20803a")
        for i, (x, z, roll, hue) in enumerate(((0.12, 0.905, 6, PLAIN), (0.135, 0.89, -8, (0.6, 0.62, 0.66, 0)), (0.23, 0.925, 4, (0.62, 0.42, 0.42, 0)))):  # coupons, for things they were going to buy; one hangs over the plan
            with at(p, (x, -0.0004 - 0.003 * i, z), roll=roll):
                page(p, 0.082, 0.057, hue, ((1, -1, 0.012 + 0.006 * i), (-1, -1, 0.006)), 3, 3, shows="coupon", belly=0.004, cast=door)
        magnet(p, 0.13, -0.005, 0.91, "#d8a020"), magnet(p, 0.23, -0.0078, 0.945, "#c02020")
        with at(p, (0.25, -0.0004, 0.79), roll=-4):  # her, at this counter, last year
            page(p, 0.088, 0.107, PLAIN, ((1, -1, 0.012),), 3, 3, shows="instant_girl", belly=0.004, cast=door)
        magnet(p, 0.25, -0.0016, 0.833, "#c02020")
    # What does not fit anywhere else goes on top
    with at(p, (0.65, 6.91, 1.704), 8):
        p.lathe([(0.105, 0), (0.105, 0.058), (0.109, 0.0585), (0.108, 0.073), (0.0005, 0.0755)], "enamel", 28, tint=srgb("#1f4a7a", "enamel"))
        p.lathe([(0.1056, 0.012), (0.1056, 0.05)], "paper", 28, tint=ink("#c8b060"))


def washing(a: Asset) -> None:
    """Half of it folded. Her other uniform is done, and hangs where she will see it."""
    p = a.near
    dyes = ("#8aa8b8", "#c8b890", "#a86a60", "#8a9a70", "#c8c0b0", "#5a6a8a")
    with on(p, "W", LEFT, 5.49, 0.921):
        for x, n, w, k in ((-0.17, 3, 0.25, 0), (0.13, 2, 0.2, 2)):  # towels; small shirts
            z = 0.0005
            for i in range(n):
                with at(p, (x + 0.007 * math.sin(i * 2.1), -0.4, z), 3 * math.sin(i * 3.3)):
                    z += in_folds(p, w, 0.27 if k == 0 else 0.2, 0.05 if k == 0 else 0.034, srgb(dyes[(i + k) % 6], "wool" if k == 0 else "cloth_plain"), "wool" if k == 0 else "cloth_plain", i)
    with on(p, "W", LEFT, 4.80, 0.9235), at(p, (0, -0.42, 0), 5):  # the basket, and what is still in it
        wash_basket(p, dyes)
    # Two taps behind them, hoses going down, red for the hot one
    with on(p, "W", LEFT, 4.96, 1.24):
        soft(p, (-0.11, -0.012, -0.05), (0.11, 0, 0.05), 0.004, "enamel", ENAMEL, "k")
        for s, hue in ((-1, "#a02420"), (1, "#24407a")):
            with at(p, (s * 0.06, -0.012, 0.012)):
                p.tube([(0, 0, 0), (0, -0.045, 0), (0, -0.055, -0.012), (0, -0.055, -0.04)], [0.011, 0.011, 0.0115, 0.0125], "chrome", 12, BRASS_C)
                p.lathe([(0.005, 0.008), (0.005, 0.03), (0.021, 0.032), (0.022, 0.038), (0.0004, 0.04)], "metal", 14, (0, -0.03, 0), srgb(hue, "metal"))
                p.tube(bend([(0, -0.055, -0.038), (0.0, -0.056, -0.09), (s * 0.02, -0.03, -0.135), (0.025 * s, -0.0105, -0.19), (0.025 * s, -0.0105, -0.32)], 3), 0.0095, "rubber", 8, (0.8, 0.8, 0.8, 0), caps=False)
    # A shelf over them, with what one washes with
    with on(p, "W", LEFT, 5.13, 1.6):  # high enough for the washer's lid
        soft(p, (-0.6, -0.24, 0), (0.6, 0, 0.02), 0.004, "oak", OAK, "k")
        # A bare bulb screwed under it, with a chain: whoever folded the wash left it on
        p.lathe([(0.022, -0.031), (0.031, -0.028), (0.0345, 0.0)], "glaze", 18, (0.1, -0.13, 0), ENAMEL)
        p.lathe([(0.0005, -0.085), (0.0115, -0.0825), (0.0215, -0.075), (0.0268, -0.0635), (0.0265, -0.054), (0.0205, -0.042), (0.0145, -0.033), (0.013, -0.028)], "lit", 14, (0.1, -0.13, 0), glow("#ffd090", 5))
        p.tube([(0.125, -0.13, -0.02), (0.13, -0.135, -0.16)], 0.0015, "metal", 3, caps=False)
        a.lamp("ceiling", (0.1, -0.13, -0.065), 0.24, (1, 0.45, 0.14), 0.03, "kitchen")
        for x in (-0.45, 0.45):
            with at(p, (x, 0, 0)):
                bracket(p, 0.2, 0.18, dim(OAK, 0.9))
        for x, w, d, h, hue, band in ((-0.44, 0.2, 0.12, 0.27, "#c87a20", "#d8d060"), (-0.22, 0.15, 0.1, 0.2, "#2a5a9a", "#d8d4c4")):
            with at(p, (x, -0.12, 0.02), 7 - 40 * (w < 0.17) * 0.3):
                if w > 0.17:
                    soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.0025, "paper", ink(hue), "bf")
                    covered(p, "wares", "soap", w, h, lambda u, v, w=w, d=d, h=h: np.c_[(u - 0.5) * w, -d / 2 - 0.003 * np.sin(u * math.pi) * np.sin(v * math.pi), v * h], 3, 3)
                    continue
                soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.0025, "paper", ink(hue), "b")
                disc_front(p, 0, -d / 2 - 0.0008, h * 0.6, w * 0.34, ink(band), 18, "paper")
                lines(p, -w * 0.36, w * 0.36, h * 0.18, 3, 0.012, band, -d / 2 - 0.0008, 0.003)
        with at(p, (0.0, -0.12, 0.02)):
            p.lathe([(0.052, 0), (0.055, 0.007), (0.055, 0.148), (0.049, 0.169), (0.0275, 0.19), (0.0205, 0.203), (0.0262, 0.2045), (0.0258, 0.231), (0.0005, 0.2325)], "plastic", 20, tint=srgb("#c8c8c0", "plastic"))
            p.lathe([(0.0553, 0.03), (0.0553, 0.135)], "paper", 20, tint=ink("#2a6a7a"))
            for z in (0.043, 0.122):
                p.lathe([(0.0555, z), (0.0555, z + 0.004)], "paper", 20, tint=ink("#d8d4c4"))
            round_the(p, 0.056, lambda: write(p, "SOFT", 0, 0.074, 0.02, ink("#d8d4c4"), 0, 0.16, middle=True))
        with at(p, (0.32, -0.13, 0.0205), 62):
            iron(p)
    # The uniform on the furnace's door
    with on(p, "W", LEFT, 6.75, 1.9), at(p, (0, -0.02, 0)):
        uniform(p, (0.86, 0.86, 0.84, 0))


def small_shoe(p: Mesh, t: Tint) -> None:
    """A slipper, toe toward -y: a felt sole, an upper that has taken the shape of her foot, a roll of fleece round its mouth, trodden flat behind."""
    half = [(0.0, 0.127), (0.022, 0.122), (0.034, 0.1), (0.0365, 0.06), (0.035, 0.015), (0.042, -0.035), (0.0455, -0.075), (0.039, -0.108), (0.022, -0.13), (0.0, -0.136)]
    o = smoothed([*half, *[(-x, y) for x, y in half[-2:0:-1]]], 1)[::-1]
    n = len(o)
    ring_ = lambda k, z: np.c_[o * k, np.full(n, z)]
    loops(p, [ring_(0.96, 0.0), ring_(1.0, 0.003), ring_(1.005, 0.0135), ring_(0.985, 0.0165)], "wool", [dim(t, 0.5), dim(t, 0.55), dim(t, 0.6), dim(t, 0.8)])
    p.poly(ring_(0.985, 0.0165), "wool", dim(t, 1.3))
    pad(p, (-0.027, 0.02, 0.0135), (0.027, 0.112, 0.0195), 0.0035, "wool", dim(t, 1.42), 0.0015, 1, "b", k=1)  # where her heel goes
    m, k = 10, 7
    y_, w_, h_ = (0.0, 0.03, 0.12, 0.3, 0.55, 0.8, 1.0), (0.008, 0.019, 0.034, 0.0435, 0.0465, 0.0445, 0.0425), (0.003, 0.012, 0.023, 0.034, 0.045, 0.056, 0.062)

    def upper(u: np.ndarray, v: np.ndarray, g: float = 0.0) -> np.ndarray:
        a = math.pi * (1 - u)
        w, h = np.interp(v, y_, w_) - g, np.interp(v, y_, h_) - g
        c, s = np.cos(a), np.sin(a)
        crease = 0.0016 * np.sin(v * 24) * s * (v > 0.4) * (v < 0.9)
        return np.c_[np.sign(c) * np.abs(c) ** 0.8 * w, -0.1365 + 0.14 * v + 0.012 * s * (v > 0.99), 0.0135 + (np.abs(s) ** 0.85) * h - crease]
    p.grid(upper, m, k, "wool", t)
    p.grid(lambda u, v: upper(1 - u, 0.5 + 0.5 * v, 0.003), m, 2, "wool", dim(t, 0.5))
    s = np.linspace(0, 1, 15)
    line = upper(s, np.ones(15))
    p.tube(line + np.c_[0 * s, 0.002 * np.sin(s * 40), 0.0015 * np.sin(s * 31)], 0.0072 + 0.0011 * np.sin(np.arange(15) * 2.3), "wool", 6, (0.85, 0.82, 0.75, 0))


def way_home(a: Asset) -> None:
    """From the garage: her slippers side by side on the mat, her dressing gown on the door."""
    p = a.near
    with at(p, (3.36, 4.93, 0), -91):
        p.bevel_box((-0.3, -0.2, 0), (0.3, 0.2, 0.012), 0.005, "wool", srgb("#4a5a44", "wool"))
        for x, yaw in ((-0.058, 1.5), (0.058, -2)):
            with at(p, (x, -0.02, 0.012), yaw):
                small_shoe(p, srgb("#a85a68", "wool"))
    with on(p, "E", 3.728, 4.98, 1.74):
        t = srgb("#a86a74", "wool")
        soft(p, (-0.02, -0.006, -0.03), (0.02, 0, 0.03), 0.004, "chrome", BRASS_C, "k")
        gown(p, t)


def on_the_floor(a: Asset) -> None:
    p = a.near
    # The walker, turned toward the door they all went out by
    with at(p, (0.98, 4.90, 0), 128):
        walker(p)
        a.solid_circle((0, 0), 0.28, 0.6)
    # The cat's two bowls by the back door, one of them licked clean
    mat = lambda g, z: raise_(oblong(-0.35 + g, 7.17 + g, 0.045 - g, 7.39 - g, 0.03, 2), z)
    loops(p, [mat(0, 0.0004), mat(0.0015, 0.0035), mat(0.005, 0.0035)], "rubber", (0.7, 0.68, 0.62, 0), cap=True)
    for x, y, hue, full in ((-0.255, 7.29, "#a8262a", False), (-0.055, 7.27, "#2f5a80", True)):
        p.lathe([(0.084, 0), (0.0835, 0.006), (0.071, 0.041), (0.067, 0.044), (0.063, 0.042), (0.052, 0.012)], "glaze", 26, (x, y, 0.0035), srgb(hue, "glaze"))
        if full:
            disc(p, (x, y, 0.032), 0.059, "ice", (0.35, 0.38, 0.4, 0), 26)
        else:
            disc(p, (x, y, 0.0157), 0.053, "glaze", srgb(hue, "glaze"), 26)
            p.poly([(*q, 0.0161) for q in blob(x, y, 0.028, 3, 24)], "paint", srgb("#4a2a18"))
    for i in range(6):
        q, r = i * 2.4, 0.1 + 0.012 * (i % 4)
        with at(p, (-0.255 + r * math.cos(q), 7.27 + 0.7 * r * math.sin(q), 0.0), scale=2.0):
            crumb(p, 0, 0, 0.0018, np.random.default_rng(i))
    # Between the two ways in: the broom, and two pictures by the girl
    with on(p, "S", 1.55, 4.40), at(p, (0, -0.16, 0), pitch=-6.5):
        p.tube([(0, 0, 0.27), (0, 0, 0.29), (0, 0, 1.35), (0, 0, 1.36)], [0.0165, 0.0115, 0.0115, 0.006], "paint", 12, srgb("#9a2a2a"))
        n = 18  # straw, sewn twice across, worn down on one side
        rows = []
        for z, w, d in ((0.012, 0.155, 0.02), (0.1, 0.125, 0.024), (0.16, 0.085, 0.024), (0.215, 0.042, 0.022), (0.28, 0.017, 0.016)):
            t = np.arange(n) / n * 2 * math.pi
            e = z + (0.012 * np.sin(t * 5) + 0.012 * np.cos(t) if z < 0.02 else 0)
            rows.append(np.c_[w * np.cos(t) * (1 + 0.03 * np.sin(t * 6)), d * np.sin(t) * (1 + 0.25 * np.sin(t * 6)), np.full(n, z) + e - z])
        straw = srgb("#b88e4c", "wood_raw")
        loops(p, rows, "wood_raw", [dim(straw, k) for k in (0.65, 1.0, 1.1, 0.95, 0.8)], first=True)
        for z, w in ((0.1, 0.129),):
            loops(p, [np.c_[w * np.cos(t), 0.0305 * np.sin(t), np.full(n, z + e)] for e in (-0.002, 0.002)], "cloth_plain", srgb("#a02a26", "cloth_plain"))
    for x, z, w, h, what, roll in ((1.27, 1.62, 0.2, 0.25, "rocket_crayon", -1.2), (1.0, 1.53, 0.25, 0.2, "cat_crayon", 0.8)):  # hers, and good enough for a frame
        with on(p, "S", x, 4.40, z, roll):
            framed(p, "prints", what, w, h, "walnut", border=0.018)
    # Her mother's apron, a small white hand on it
    with on(p, "S", 0.645, 4.40, 1.62):
        p.tube([(0, 0, 0.012), (0, -0.03, 0.008), (0, -0.036, 0.022)], [0.005, 0.004, 0.006], "chrome", 6, BRASS_C)
        p.tube(bend([(-0.075, -0.012, -0.12), (-0.05, -0.02, -0.03), (0, -0.026, 0.012), (0.05, -0.02, -0.03), (0.075, -0.012, -0.12)], 2), 0.004, "cloth_plain", 4, srgb("#8a9a78", "cloth_plain"), caps=False)
        with at(p, (0, 0, -0.115)):
            dye, band = srgb("#6f8260", "cloth_plain"), srgb("#c0b494", "cloth_plain")
            x = hung(p, ((0, 0.23), (0.5, 0.215), (0.62, 0.18), (0.7, 0.11), (1, 0.085)), 0.84, "cloth_plain", dye, full=1.28, nu=12, nv=11, deep=0.04, off=0.014, held=0.05, seed=9, back=False, stiff=0.2, hue=None)
            first = mark(p)
            for u, z in ((-0.045, -0.5), (0.06, -0.47)):
                for k in range(5):
                    s, r = math.radians(35 + 27 * k), (0.03, 0.036, 0.038, 0.035, 0.026)[k]
                    stroke(p, np.linspace((u + 0.012 * math.cos(s), z + 0.012 * math.sin(s)), (u + r * math.cos(s), z + r * math.sin(s)), 4), 0.009, dim(FLOUR, 0.85), 0, k, mat="cloth_plain")
                disc_front(p, u, 0, z, 0.0165, dim(FLOUR, 0.82), 9, "cloth_plain")
            cling(p, first, x, 0.0065)
            p.tube(np.array([(*x[0, i, :2] - (0, 0.003), x[0, i, 2] + 0.012) for i in range(13)]), 0.0035, "cloth_plain", 3, band, caps=False)
            for s in (-1, 1):
                e = x[6, 0 if s < 0 else 12]
                p.tube(bend([tuple(e), (e[0] + s * 0.014, e[1] - 0.004, e[2] - 0.06), (e[0] + s * 0.012, e[1] + 0.002, e[2] - 0.3)], 2), 0.0045, "cloth_plain", 4, dim(dye, 1.1), caps=False)
    # The bin, too full of one evening's paper for its lid
    with at(p, (-1.56, 6.10, 0), 12):
        p.lathe([(0.12, 0), (0.127, 0.008), (0.155, 0.385), (0.164, 0.388), (0.166, 0.397), (0.158, 0.404), (0.151, 0.396), (0.13, 0.12), (0.0005, 0.12)], "plastic", 24, tint=srgb("#5a5040", "plastic"))
        for x, y, z, r, hue, k in ((-0.05, 0.03, 0.26, 0.085, "#1e4a30", 4), (0.06, -0.03, 0.28, 0.08, "#a8262a", 7), (0.0, 0.06, 0.35, 0.065, "#c8b48c", 9)):
            with at(p, (x, y, z), 40 * k):
                ball_of_paper(p, r, ink(hue), k)
        ribbon(p, [(0.05, -0.05, 0.43), (0.14, -0.1, 0.45), (0.185, -0.13, 0.36), (0.175, -0.14, 0.2), (0.2, -0.15, 0.12)], 0.018, "paper", (ink("#b02020"),), [(0, 0, 1), (0.4, -0.4, 0.8), (0.8, -0.6, 0), (0.8, -0.6, 0), (0.9, -0.3, 0)], 3)
        a.solid_circle((0, 0), 0.16, 0.5)
    with at(p, (-1.2, 6.02, 0), 70):  # one that missed
        ball_of_paper(p, 0.05, ink("#a8262a"), 13)


def paper_chain(p: Mesh, x0: float, x1: float, y: float, high: float, sag: Sequence[float], n: int) -> None:
    """Glued by her, in three colours until the green ran out."""
    s = (np.arange(n) + 0.5) / n
    m = len(sag)
    hang = lambda q: high - np.interp(np.floor(np.clip(q, 0, 0.9999) * m), range(m), sag) * 4 * ((q * m) % 1.0) * (1 - (q * m) % 1.0)
    for i, q in enumerate(s):
        x, z = x0 + (x1 - x0) * q, float(hang(q))
        lean = math.degrees(math.atan2(float(hang(min(q + 0.004, 0.9999)) - hang(q - 0.004)), (x1 - x0) * 0.008))
        hue = ("#a01c20", "#1f6a38", "#c8b48c")[i % 3] if i < n * 0.7 else ("#a01c20", "#c8b48c")[i % 2]
        with at(p, (x, y, z), pitch=90 * (i % 2) + 12 * math.sin(i * 2.3), roll=-lean):
            k = 6
            v = np.array([(0.05 * math.cos(t), w, 0.034 * math.sin(t)) for w in (-0.011, 0.011) for t in np.arange(k) / k * 2 * math.pi])
            f = [(j, (j + 1) % k, k + (j + 1) % k, k + j) for j in range(k)]
            p.add(v, f, "paper", dim(ink(hue), 0.75), smooth=True)
            p.add(v * (1.02, 1, 1.02), [q_[::-1] for q_ in f], "paper", ink(hue), smooth=True)


def kitchen(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    cupboards(a)
    stove(a)
    fridge(a)
    laundry(a)
    baking(a)
    by_the_sink(a)
    by_the_stove(a)
    on_the_fridge(a)
    washing(a)
    way_home(a)
    on_the_floor(a)
    paper_chain(p, 1.92, 3.60, 4.35, 2.105, (0.11, 0.15), 17)
    woven(p, first)
    unseen(p, first, a.lamps)


# --- Where they eat
def seat_outline(k: float = 1.0) -> np.ndarray:
    """Of a chair's cushion: wider in front, its corners round."""
    q = oblong(-1, -1, 1, 1, 0.5, 5)
    return np.c_[q[:, 0] * (0.205 - 0.018 * q[:, 1]) * k, q[:, 1] * 0.2 * k]


def seat_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Of the vinyl over the foam, pressed a little hollow where one sits."""
    r = np.sqrt(np.clip((x / 0.205) ** 4 + (y / 0.2) ** 4, 0, 1)) ** 0.5
    return 0.449 + 0.014 * np.interp(r, (0, 0.45, 0.8, 1.0), (0.75, 1.0, 0.75, 0))


def dinette(p: Mesh, mended: bool = False, tied: Tint | None = None) -> None:
    """One of the set of four that came with the table: red vinyl on bent tube, 1958, a wedding present of his parents'. mended: silver tape over a split. tied: a cushion somebody sewed for it."""
    tube_: Tint = (0.55, 0.55, 0.55, 0)
    for s in (-1, 1):  # one tube from foot to foot, the seat between
        way = bend([(s * 0.2, 0.235, 0.012), (s * 0.186, 0.185, 0.36), (s * 0.182, 0.15, 0.408), (s * 0.182, -0.13, 0.408), (s * 0.186, -0.172, 0.36), (s * 0.2, -0.205, 0.012)], 2)
        p.tube(way[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10]], 0.0114, "chrome", 7, tube_, caps=False)
        for y in (0.235, -0.205):
            p.lathe([(0.0145, 0), (0.0152, 0.022), (0.0118, 0.0265)], "rubber", 10, (s * 0.2, y, 0))
    p.tube([(-0.182, 0.06, 0.408), (0.182, 0.06, 0.408)], 0.008, "chrome", 7, tube_, caps=False)
    back = bend([(-0.186, 0.12, 0.4), (-0.186, 0.185, 0.47), (-0.184, 0.215, 0.62), (-0.175, 0.243, 0.785), (-0.16, 0.249, 0.832), (-0.115, 0.252, 0.853), (0.115, 0.252, 0.853), (0.16, 0.249, 0.832), (0.175, 0.243, 0.785), (0.184, 0.215, 0.62), (0.186, 0.185, 0.47), (0.186, 0.12, 0.4)], 2)
    p.tube(back[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]], 0.0114, "chrome", 7, tube_, caps=False)
    o = seat_outline()
    ring_ = lambda k, z=None: np.c_[o * k, seat_height(o[:, 0] * k, o[:, 1] * k) if z is None else np.full(len(o), z)]
    t = VINYL
    loops(p, [ring_(0.99, 0.419), ring_(1.008, 0.447), ring_(0.9), ring_(0.5)], "plastic", [dim(t, 0.6), dim(t, 1.05), t, dim(t, 1.12)], cap=True, first=True)
    loops(p, [ring_(1.013, 0.4445), ring_(1.012, 0.4495), ring_(0.985, 0.4515)], "plastic", srgb("#b8ae92", "plastic"))  # its welt
    with at(p, (0, 0.226, 0.735), pitch=-8):  # the back, in a frame of its own
        q = oblong(-0.17, -0.125, 0.17, 0.125, 0.075, 4)
        sheet_ = lambda k, y: np.c_[q[:, 0] * k, np.full(len(q), y) - 0.02 * (q[:, 0] * k / 0.17) ** 2 * (y < 0), q[:, 1] * k]
        loops(p, [sheet_(1.0, 0.003), sheet_(1.0, -0.012), sheet_(0.9, -0.024), sheet_(0.6, -0.031)], "plastic", [dim(t, 0.8), t, dim(t, 1.05), t], cap=True, first=True)
    if mended:
        k = np.array([(0.05, -0.17), (0.155, -0.125), (0.14, -0.09), (0.035, -0.135)])
        p.poly(np.c_[k, seat_height(k[:, 0], k[:, 1]) + 0.0016], "metal", (0.5, 0.5, 0.5, 0))
    if tied:
        with at(p, (0, -0.005, 0.449)):
            puff(p, (-0.18, -0.175, 0), (0.18, 0.175, 0.045), 0.0225, "cloth_plain", tied, 0.016, 3, skip="b", wob=0.006, seed=4)
            for s in (-1, 1):
                p.tube(bend([(s * 0.17, 0.165, 0.02), (s * 0.19, 0.2, 0.03), (s * 0.2, 0.19, -0.02), (s * 0.205, 0.185, -0.12)], 1), 0.004, "cloth_plain", 4, dim(tied, 0.8), caps=False)


def lamp_leaded(a: Asset, x: float, y: float, low: float) -> None:
    """Coloured glass in lead over the table: cream above, a wreath of leaves and fruit round its rim, one pane mended. Each pane is as bright as its corners lie near the bulb."""
    p, k = a.near, 20
    prof = [(0.246, 0.0), (0.243, 0.05), (0.218, 0.098), (0.168, 0.142), (0.1, 0.175), (0.045, 0.19)]
    bulb = np.array([0, 0, 0.075])
    an = np.arange(k) / k * 2 * math.pi
    rim = [0.009 * math.sin(i * math.pi / 2) ** 2 for i in range(k)]
    v = np.array([(r * math.cos(q), r * math.sin(q), z - (rim[i] if j == 0 else 0)) for j, (r, z) in enumerate(prof) for i, q in enumerate(an)])
    near = 0.0205 / ((v - bulb) ** 2).sum(1)  # by the square of the distance, one at the hottest
    fruit, leaf, cream = ("#c02414", "#d8701c", "#c02414", "#7a1c50"), ("#1f7a30", "#3a8a2c"), ("#f89038", "#f0842c", "#fa9c44")
    warm = (0.3, 0.36, 0.62, 1.0, 0.85, 0.5)  # row by row from the rim: hot above the bulb, dim at both ends
    faces, tone = [], []
    for j in range(5):
        for i in range(k):
            f = (j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)
            hue, much = (fruit[(i // 2) % 4] if i % 2 else leaf[i // 2 % 2], 0.55) if j == 0 else (cream[(i * (3 + 2 * j)) % 3], 0.36 + 0.045 * ((i * 7 + j) % 3))
            if (i, j) == (5, 1):
                hue, much = "#ffc070", 0.6
            t = np.tile(glow(hue, 1), (4, 1))
            row = np.array(f) // k
            t[:, 3] = much * (near[list(f)] ** 1.1 * 1.1 if j == 0 else np.array(warm)[row]) / 8
            if j:  # old glass: the less light comes through it the redder it is
                t[:, 1:3] *= np.c_[0.72 + 0.28 * np.array(warm)[row], 0.45 + 0.55 * np.array(warm)[row]]
            faces.append(f)
            tone.append(t)
    with at(p, (x, y, low)):
        patch(p, v, faces, "lit", tone, smooth=False)
        inner = [np.c_[r * 0.975 * np.cos(an), r * 0.975 * np.sin(an), np.full(k, z)] for r, z in (prof[0], prof[2], prof[4])]
        loops(p, [q[::-1] for q in inner], "lit", [glow("#ffb050", m) for m in (0.4, 0.9, 0.5)])
        lead: Tint = (0.12, 0.1, 0.08, 0)
        for i, q in enumerate(an):
            for j in range(4) if i % 2 == 0 else range(2):
                (r0, z0), (r1, z1) = prof[j], prof[j + 1]
                z0 -= rim[i] if j == 0 else 0
                s0, s1 = 0.0031 / r0, 0.0031 / r1
                p.poly([(r * 1.008 * math.cos(q + s), r * 1.008 * math.sin(q + s), z) for r, s, z in ((r0, -s0, z0), (r0, s0, z0), (r1, s1, z1 + 0.001), (r1, -s1, z1 + 0.001))], "metal", lead)
        for r, z in prof[1:4]:
            p.lathe([(r * 1.011, z - 0.0026), (r * 1.004, z + 0.0026)], "metal", k, tint=lead)
        p.lathe([(0.052, 0.186), (0.047, 0.2), (0.016, 0.214), (0.012, 0.222), (0.018, 0.236), (0.004, 0.262)], "chrome", 18, tint=BRASS_C)
        p.lathe([(0.0005, 0.036), (0.018, 0.043), (0.029, 0.066), (0.02, 0.09), (0.013, 0.102)], "lit", 16, tint=(1, 0.72, 0.4, 0.62))
        p.tube([(0, 0, 0.1), (0, 0, 0.19)], 0.014, "chrome", 6, BRASS_C, caps=False)
        links = 8
        rise = CEIL - low - 0.29
        for i in range(links):  # its chain
            z, turn = 0.262 + rise * (i + 0.5) / links, 90 * (i % 2)
            h = rise / links * 0.6
            with at(p, (0, 0, z), turn):
                p.tube([(0.0095 * math.sin(q), 0, h * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 11)], 0.0022, "chrome", 5, BRASS_C, caps=False)
        cable(p, [(0.004, 0, 0.255), (-0.006, 0.006, 0.255 + rise * 0.5), (0.004, 0, 0.262 + rise)], 0.0024, srgb("#6a5a38", "plastic"), 5, 4)
        with at(p, (0, 0, CEIL - low), pitch=180):
            p.lathe([(0.062, 0), (0.057, 0.014), (0.016, 0.026), (0.007, 0.042)], "chrome", 22, tint=BRASS_C)
        a.lamp("ceiling", (0, 0, 0.03), 0.45, room="dining", size=0.035)


def table_dinette(a: Asset) -> None:
    """Laminate, a ribbed band round its edge, legs of bent tube; the leaf is in, for tomorrow. Its cloth has been shoved to one end to make room for the box."""
    p = a.near
    pearl = srgb("#b4ab96", "enamel")
    with at(p, (TX, TY, 0)):
        o = oblong(-0.447, -0.747, 0.447, 0.747, 0.06, 6)
        first = mark(p)
        k = len(p.faces)
        for y0, y1 in ((-0.747, -0.1905), (-0.1895, 0.1895), (0.1905, 0.747)):  # two halves and the leaf
            q = [v for v in o if y0 - 1e-6 <= v[1] <= y1 + 1e-6]
            q += [(s * 0.447, y) for s in (-1, 1) for y in (y0, y1) if abs(abs(y) - 0.747) > 1e-6]
            q.sort(key=lambda v, m=(y0 + y1) / 2: math.atan2(v[1] - m, v[0]))
            p.poly([(*v, TZ) for v in q], "enamel", pearl)
        level(p, -0.447, -0.2, 0.447, 0.2, TZ - 0.002, "rubber")
        age(p, first, lambda x, y, z: 1 - 0.05 * np.sin(x * 7 + y * 5) * (z > TZ - 0.001))
        sweep(p, [tuple(v) for v in o], [(-0.002, TZ + 0.0012), (0.002, TZ + 0.0008), (0.0034, TZ - 0.004), (0.0012, TZ - 0.012), (0.0034, TZ - 0.018), (0.0012, TZ - 0.026), (0.003, TZ - 0.033), (-0.01, TZ - 0.035)], "metal", srgb("#a8a59c", "metal"), True)
        top = range(k, len(p.faces))
        p.box((-0.39, -0.67, TZ - 0.09), (0.39, 0.67, TZ - 0.034), "enamel", dim(pearl, 0.8), skip="bt")
        for sx in (-1, 1):
            for sy in (-1, 1):
                foot = np.array([sx * 0.415, sy * 0.705, 0.012])
                for d, r, n in (((0.0, 0.0), 0.0165, 12), ((-0.055, -0.03), 0.0095, 8)):
                    p.tube([(sx * (0.365 + d[0]), sy * (0.62 + d[1]), TZ - 0.04), (sx * (0.378 + d[0]), sy * (0.645 + d[1]), TZ - 0.14), foot + (sx * d[0] * 0.25, sy * d[1] * 0.25, 0)], r, "chrome", n, (0.55, 0.55, 0.55, 0), caps=False)
                p.lathe([(0.0205, 0), (0.0195, 0.022), (0.016, 0.026)], "rubber", 14, (foot[0], foot[1], 0))
        # The cloth: flat under what stands on it, in folds where it was pushed, over the edge on three sides
        nu, nv = 24, 13
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        x, y = -0.64 + 1.28 * u, 0.3 + 0.655 * v
        for line, edge_ in ((x, 0.4536), (y, 0.7536)):  # one row lies on the very edge, or the corner of the top would come through
            near = np.abs(np.abs(line) - edge_) < 0.0262 if line is x else np.abs(line - edge_) < 0.0252
            line[near] = np.sign(line[near]) * edge_
        extra = 0.075 * (1 - np.clip(v / 0.2, 0, 1)) ** 1.0
        # It starts bent over the edge already, what is too much at a corner standing off in one fold, as it does.
        ex, ey = np.maximum(np.abs(x) - 0.452, 0), np.maximum(y - 0.752, 0)
        spare = np.minimum(ex, ey)
        q = np.stack([np.sign(x) * (np.minimum(np.abs(x), 0.455) + 0.6 * spare + 0.05 * ex), np.minimum(y, 0.755) + 0.6 * spare + 0.05 * ey, TZ + 0.0045 - np.maximum(ex, ey) * 0.97], -1)
        flat_ = (ex + ey) == 0
        q[..., 2] += flat_ * 0.03 * np.exp(-(((v - 0.07) / 0.05) ** 2)) * (0.6 + 0.4 * np.sin(u * 11 + 1))
        still = (y > 0.395) & (y < 0.754) & (np.abs(x) < 0.454)
        q[..., 2] = np.where(still, TZ + 0.0035, q[..., 2])
        lie = fall(q, np.stack([x, y - extra], -1), still, onto=shapes(p, top), thick=0.004, seconds=1.3, stiff=0.1, rub=0.9, rounds=10, seed=8)
        ground, red, green = srgb("#c4baa2", "cloth_plain"), srgb("#8e2a28", "cloth_plain"), srgb("#3a5a3a", "cloth_plain")
        edge = lambda i, j: min(i, nu - 1 - i, nv - 1 - j)
        dyed(p, lie, np.stack([x, y], -1), "cloth_plain", lambda i, j: red if edge(i, j) == 1 else green if edge(i, j) == 3 else ground)
        a.solid_box(-0.45, -0.75, 0.45, 0.75, TZ)
    for n, (x, y, yaw) in enumerate(((0.03, 0.95, 6), (0.02, -0.95, 178), (-0.86, -0.18, 118))):  # hers, his, and the girl's, who jumped up
        with at(p, (TX + x, TY + y, 0), yaw):
            dinette(p, tied=srgb("#5a6f52", "cloth_plain") if n == 0 else None)
            a.solid_circle((0, 0.02), 0.19, 0.95)


def highchair(a: Asset) -> None:
    p = a.near
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.tube([(sx * 0.13, sy * 0.13, 0.56), (sx * 0.165, sy * 0.17, 0.28), (sx * 0.2, sy * 0.21, 0)], [0.015, 0.0185, 0.012], "oak", 10, PINE, caps=False)
        p.tube([(sx * 0.165, -0.17, 0.27), (sx * 0.165, 0.0, 0.27), (sx * 0.165, 0.17, 0.27)], [0.0075, 0.0105, 0.0075], "oak", 8, PINE, caps=False)
        p.tube([(sx * 0.145, 0.14, 0.56), (sx * 0.15, 0.19, 0.95)], [0.013, 0.011], "oak", 9, PINE, caps=False)
        p.tube(bend([(sx * 0.15, 0.165, 0.76), (sx * 0.17, 0.0, 0.768), (sx * 0.165, -0.15, 0.755)], 3), 0.0125, "oak", 10, dim(PINE, 1.1))
        p.tube([(sx * 0.15, -0.09, 0.56), (sx * 0.165, -0.1, 0.76)], 0.009, "oak", 8, PINE, caps=False)
    seat = lambda g, z: raise_(oblong(-0.165 + g, -0.155 + g, 0.165 - g, 0.155 - g, 0.05, 4), z)
    loops(p, [seat(0.006, 0.543), seat(0, 0.552), seat(0, 0.566), seat(0.007, 0.573)], "oak", PINE, cap=True, first=True)
    crest = [(-0.17, 0.865), (0.17, 0.865), (0.1745, 0.91), (0.17, 0.936), (0.15, 0.953), (0.11, 0.9645), (0.055, 0.9725), (0, 0.975), (-0.055, 0.9725), (-0.11, 0.9645), (-0.15, 0.953), (-0.17, 0.936), (-0.1745, 0.91)]
    with at(p, (0, 0.168, 0)):
        slab(p, crest, 0.02, "oak", PINE, True)
    for i in range(5):
        u = -0.1 + 0.05 * i
        p.tube([(u, 0.14, 0.57), (u, 0.177, 0.87)], 0.006, "oak", 7, PINE, caps=False)
    soft(p, (-0.17, -0.235, 0.27), (0.17, -0.165, 0.285), 0.004, "oak", PINE)
    puff(p, (-0.13, -0.12, 0.572), (0.13, 0.13, 0.602), 0.014, "cloth_plain", srgb("#5a86a8", "cloth_plain"), 0.004, skip="bk")
    t = srgb("#c8c4b2", "plastic")  # its tray, with a rim against what gets spilt
    tray = lambda g, z: raise_(oblong(-0.212 + g, -0.362 + g, 0.212 - g, -0.1 - g, (0.055, 0.02, 0.02, 0.055), 5), z)
    loops(p, [tray(0.012, 0.766), tray(0, 0.775), tray(0.001, 0.794), tray(0.007, 0.796), tray(0.018, 0.784)], "plastic", t, cap=True, first=True)
    a.solid_box(-0.21, -0.34, 0.21, 0.21, 0.95)


# --- What came with the thing in the visitor's hand. Its outline from the side, lens to the left: once as a drawing, once as a hole.
ABOVE = ((-0.15, 0.0), (-0.15, 0.036), (-0.1, 0.036), (-0.097, 0.05), (-0.085, 0.062), (-0.035, 0.062), (-0.02, 0.046), (0.028, 0.046), (0.036, 0.07), (0.132, 0.078), (0.152, 0.064), (0.148, 0.036), (0.12, 0.03), (0.118, 0.0))
BELOW = ((-0.15, 0.0), (-0.15, -0.036), (-0.1, -0.036), (-0.092, -0.054), (-0.062, -0.072), (0.1, -0.072), (0.118, -0.056), (0.118, 0.0))


def videobox(p: Mesh) -> None:
    """The carton, its lid thrown back: printed board, grey inside, that has been to the attic; in polystyrene the hollow where it lay, and a small one for the battery. Its tape has been torn off."""
    w, d, h, t, rng = 0.24, 0.125, 0.215, 0.003, np.random.default_rng(6)
    grey, pale, blue = ink("#7c766b"), ink("#aaa396"), ink("#14235c")
    slack = lambda u, v, k: k * np.sin(u * math.pi) * np.sin(v * math.pi) ** 0.7 + 0.0007 * np.sin(u * 19 + v * 7)  # its sides have bowed
    for yaw, half, deep, name, bow in ((0, w, d, "box_front", 0.0035), (180, w, d, "box_front", -0.001), (90, d, w, "box_end", 0.003), (-90, d, w, "box_end", 0.002)):
        with at(p, yaw=yaw):
            start = mark(p)
            covered(p, "wares", name, 2 * half, h, lambda u, v, a=half, b=deep, k=bow: np.c_[(u * 2 - 1) * a, -b - slack(u, v, k), v * h], 4 if half == w else 3, 3)
            age(p, start, lambda x, y, z, a=half: 1 - 0.2 * np.exp(-((z / 0.02) ** 2)) - 0.1 * np.exp(-(((a - np.abs(x)) / 0.02) ** 2)))
            for s in (-1, 1):  # where two sides meet the print is rubbed off the fold
                z = np.linspace(0, h, 7)
                e = 0.0012 + 0.0042 * rng.random(7) ** 3 + 0.004 * (np.arange(7) % 6 == 0)
                v_ = np.vstack([np.c_[np.full(7, s * (half + 0.0004)), np.full(7, -deep - 0.0006), z], np.c_[s * (half - e), np.full(7, -deep - 0.0008), z]])
                p.add(v_, [(i, i + 1, 8 + i, 7 + i)[:: -s] for i in range(6)], "paper", pale)
    # Inside, and the cut edge of the board
    a, b, z, deep = w - t, d - t, h - 0.03, 0.075
    loops(p, [raise_(oblong(-g[0], -g[1], g[0], g[1], 0.0005, 0), q) for g, q in (((w, d), h - 0.002), ((w, d), h), ((a, b), h), ((a, b), z))], "paper", [pale, pale, pale, dim(grey, 0.7)], smooth=False)
    first = mark(p)
    move = lambda pts: [(x - 0.052, v - 0.002) for x, v in pts]
    cell = ((0.142, 0.0), (0.142, 0.05), (0.208, 0.05), (0.208, 0.0))
    up, low = move(ABOVE), move(BELOW)
    up[0] = low[0] = (up[0][0], 0.0)
    up[-1] = low[-1] = (up[-1][0], 0.0)
    under = [(x, -v) for x, v in cell]
    foam, pit, floor = (0.5, 0.515, 0.54, 0), (0.33, 0.335, 0.34, 0), (0.2, 0.2, 0.2, 0)
    p.poly([(x, v, z) for x, v in [(-a, 0), *up, *cell, (a, 0), (a, b), (-a, b)]], "plaster", foam)
    p.poly([(x, v, z) for x, v in [(-a, 0), *low, *under, (a, 0), (a, -b), (-a, -b)]][::-1], "plaster", foam)
    for high, down in ((up, low), (cell, under)):
        o = np.array([*down, *high[::-1][1:-1]])
        mid = o.mean(0)
        inner = o + (mid - o) / np.linalg.norm(mid - o, axis=1, keepdims=True) * 0.004
        loops(p, [raise_(o, z), raise_(inner, z - 0.004), raise_(inner, z - deep)], "plaster", [foam, dim(foam, 0.85), dim(pit, 0.6)], smooth=False)
        p.poly(raise_(inner, z - deep), "plaster", floor)
    for i in range(first[0], len(p.faces)):
        p.uvs[i] = p.uvs[i] * 7  # beads as fine as millet

    # Its flaps, hinged at the rim: the lid back over the table, two ears, the tongue that went under the tape. Grey on the inside, creased where somebody was in a hurry
    for (x, v, yaw, wide, long), ang, folds in (((0, d, 180, w, 2 * d), 112, ((0.05, 0.35, 0.007), (-0.11, -0.8, 0.004))), ((w, 0, 90, d - 0.004, 0.09), 158, ((0.02, 0.5, 0.005),)), ((-w, 0, -90, d - 0.004, 0.09), 141, ((-0.03, -0.4, 0.006),)), ((0, -d, 0, w * 0.96, 0.016), 222, ())):
        with at(p, (x, v, h), yaw), at(p, pitch=-(180 - ang)):
            big = long > 0.2
            nu, nv = (8, 4) if big else (5, 2) if folds else (3, 1)

            def board_(u: np.ndarray, q: np.ndarray, wide: float = wide, long: float = long, folds: tuple = folds) -> np.ndarray:
                x_, y_ = (u * 2 - 1) * wide * (0.985 + 0.015 * q), -long * (1 - q)
                bump = sum((k * np.exp(-np.abs(x_ - c - m * y_) / 0.02) for c, m, k in folds), 0 * x_)
                worn_ = np.clip((np.abs(x_) / wide + (1 - q) - 1.75) / 0.25, 0, 1)  # its far corners are bent
                return np.c_[x_, y_, bump + 0.012 * (1 - q) ** 2 * (long > 0.05) - 0.007 * worn_**2 * (long > 0.05)]
            start = mark(p)
            p.grid(board_, nu, nv, "paper", grey, smooth=False)
            age(p, start, lambda x_, y_, z_: 1 + 0.07 * np.sin(x_ * 31 + 5 * np.sin(y_ * 23)) + 0.05 * np.sin(y_ * 57))
            back = lambda u, q: board_(1 - u, q) - (0, 0, 0.0045)
            if big:  # printed as the front is
                covered(p, "wares", "box_front", 2 * wide, long, back, nu, nv)
            elif folds:
                covered(p, "wares", "box_back", 2 * wide, long, back, nu, nv)
            else:
                p.grid(back, nu, nv, "paper", blue)
            e = np.vstack([board_(np.linspace(0, 1, nu + 1), np.zeros(nu + 1)), board_(np.ones(nv), np.arange(1, nv + 1) / nv), ])
            l_ = board_(np.zeros(nv), np.arange(nv, 0, -1) / nv)
            e = np.vstack([l_, e])
            m = len(e)
            p.add(np.vstack([e, e - (0, 0, 0.0045)]), [(m + i, m + i + 1, i + 1, i) for i in range(m - 1)], "paper", pale)
            if big:  # the tuck at its far edge, bent, with what is left of the tape on it
                with at(p, (0, -long, 0.012), pitch=-62):
                    q = [(-wide * 0.965, 0, 0), (wide * 0.965, 0, 0), (wide * 0.92, -0.035, 0), (-wide * 0.92, -0.035, 0)]
                    p.poly(q[::-1], "paper", dim(grey, 1.05))
                    p.poly([(u, v_, -t) for u, v_, _ in q], "paper", blue)
                    p.poly([(-0.03, 0.0, 0.0006), (-0.031, -0.0355, 0.0006), (0.024, -0.0355, 0.0006), (0.026, 0.0, 0.0006)], "plastic", srgb("#8a6c40", "plastic"))
    # On the front the tape has taken the print with it
    y = -d - 0.0042
    torn = [(-0.034, h - 0.001), (-0.037, h - 0.02), (-0.031, h - 0.035), (-0.036, h - 0.052), (-0.022, h - 0.06), (-0.012, h - 0.056), (-0.002, h - 0.066), (0.01, h - 0.058), (0.022, h - 0.061), (0.03, h - 0.045), (0.026, h - 0.03), (0.032, h - 0.012), (0.029, h - 0.001)]
    p.poly([(x + 0.02, y, z_) for x, z_ in torn], "paper", pale)
    p.poly([(x + 0.02, y - 0.0004, z_) for x, z_ in ((-0.03, h - 0.001), (-0.031, h - 0.022), (-0.018, h - 0.03), (-0.006, h - 0.024), (0.004, h - 0.036), (0.013, h - 0.027), (0.025, h - 0.031), (0.026, h - 0.001))], "plastic", srgb("#8a6c40", "plastic"))
    for _ in range(3):  # crumbs of the foam
        q, r = float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.0014, 0.0026))
        ball(p, (q, -d - float(rng.uniform(0.012, 0.07)), r), r, "plaster", foam, 3, 2)


def ribbon(p: Mesh, points: Sequence[Sequence[float]], wide: float, mat: str, dyes: Sequence[Tint], up: Sequence[Sequence[float]] | None = None, fine: int = 4) -> None:
    """Webbing along the points, its stripes in `dyes` across it, seen from both sides. up: which way its face looks at each point."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    k = np.arange(len(q))
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    c_ = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    n = np.stack([np.interp(s, k, np.asarray(up, float)[:, j]) for j in range(3)], -1) if up is not None else np.tile((0.0, 0, 1), (len(s), 1))
    way = np.gradient(c_, axis=0)
    side = np.cross(way, n)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    m = len(dyes)
    v = np.vstack([c_ + side * wide * (j / m - 0.5) for j in range(m + 1)])
    r = len(c_)
    faces = [(j * r + i, (j + 1) * r + i, (j + 1) * r + i + 1, j * r + i + 1) for j in range(m) for i in range(r - 1)]
    tints = [dyes[j] for j in range(m) for _ in range(r - 1)]
    patch(p, v, faces, mat, tints)
    n_ = n / np.linalg.norm(n, axis=1, keepdims=True)
    patch(p, v - np.tile(n_, (m + 1, 1)) * 0.0016, [f_[::-1] for f_ in faces], mat, tints)


def manual(p: Mesh) -> None:
    """Open on its back. Left: what one sees when one looks into it. Right: the thing itself, and which lever brings things nearer."""
    w, h = 0.118, 0.165
    for s in (-1, 1):
        covered(p, "wares", "manual", 2 * w, h, lambda u, v, s=s: np.c_[u * w if s > 0 else (u - 1) * w, -0.004 - 0.011 * np.sin((u if s > 0 else 1 - u) * math.pi) ** 0.8 - 0.006 * (s > 0) * u * (1 - v) ** 3, (v - 0.5) * h], 6, 3, part=(0.5, 1.0) if s > 0 else (0.0, 0.5))
    p.box((-w, -0.0035, -h / 2 - 0.001), (w, -0.0005, h / 2 + 0.001), "paper", ink("#c8c0aa"), skip="k")


def warranty(p: Mesh) -> None:
    """Filled in as far as the date, in a hand of eight years."""
    w, h, blue, rng = 0.17, 0.115, ink("#24407a"), np.random.default_rng(8)
    p.poly([(-w / 2 - 0.001, -0.0001, -h / 2 - 0.001), (w / 2 + 0.001, -0.0001, -h / 2 - 0.001), (w / 2 + 0.001, -0.0001, h / 2 + 0.001), (-w / 2 - 0.001, -0.0001, h / 2 + 0.001)], "paper", ink("#8a9088"))
    hang(p, "wares", "warranty", w, h, -0.0006)
    write(p, "ALL OF US", -0.043, 0.0215, 0.0115, blue, -0.001, 0.12, 0.12, rng)
    write(p, "DEC 2", -0.043, 0.0055, 0.0115, blue, -0.001, 0.12, 0.12, rng)


def labels(p: Mesh) -> None:
    """Two by five to stick on tapes. One is gone, one is written and waits."""
    w, h = 0.15, 0.13
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", ink("#b8a878"))
    for i in range(10):
        x, z = -0.071 + 0.0725 * (i % 2), -h / 2 + 0.005 + 0.0245 * (i // 2)
        if i == 7:
            continue
        with at(p, (x, -0.0005, z), roll=2.5 if i == 5 else 0):
            quad(p, 0, 0, 0.069, 0.021, "paper", (1, 0.98, 0.92, 0))
            quad(p, 0, 0.0165, 0.069, 0.021, "paper", ink(("#c02a20", "#24407a")[i % 2]), -0.0004)
            if i == 8:
                write(p, "XMAS 96", 0.034, 0.0035, 0.0105, ink("#1c2a5a"), -0.0006, 0.15, 0.1, middle=True)


def charger(p: Mesh) -> None:
    """The battery sits on it and is nearly full."""
    p.bevel_box((-0.05, -0.062, 0), (0.05, 0.062, 0.034), 0.007, "plastic", srgb("#2a2a2f", "plastic"))
    p.bevel_box((-0.034, -0.034, 0.033), (0.034, 0.055, 0.062), 0.005, "plastic", srgb("#3c3c44", "plastic"))
    with flatly(p, 0, 0.01, 0.0622):
        quad(p, -0.026, -0.034, 0.026, 0.028, "paper", ink("#a8a49a"), -0.0004)
        quad(p, -0.026, 0.014, 0.026, 0.028, "paper", ink("#c02a20"), -0.0008)
        lines(p, -0.022, 0.022, 0.004, 4, 0.008, "#4a4a4a")
    for x, hue, much in ((-0.03, "#ff1808", 4.5), (-0.014, "#204020", 0.05)):
        with at(p, (x, -0.05, 0.034)):
            p.lathe([(0.0042, 0), (0.0036, 0.0025), (0.0003, 0.0035)], "lit", 6, tint=glow(hue, much))


def glass(p: Mesh, tall: float = 0.115) -> None:
    """Upside down. There is no clear stuff to make it of: so its edges, the light down its sides, and nothing between."""
    if p.clear([(0.036, 0.0), (0.0295, tall - 0.002), (0.0225, tall), (0.0005, tall), (0.0005, tall - 0.009), (0.026, tall - 0.01), (0.034, 0.0)], 16):
        return
    clear: Tint = (0.62, 0.63, 0.65, 0)
    for r, z in ((0.036, 0.0), (0.0295, tall - 0.004)):
        p.lathe([(r, z), (r - 0.001, z + 0.004)], "chrome", 10, tint=clear)
    p.lathe([(0.0295, tall - 0.001), (0.0225, tall)], "chrome", 10, tint=clear)
    for q, wide in ((0.5, 0.02), (1.9, 0.035), (2.1, 0.012), (3.9, 0.02), (4.6, 0.04)):
        v = [(r * math.cos(q + t), r * math.sin(q + t), z) for t, r, z in ((-wide, 0.036, 0.004), (wide, 0.036, 0.004), (wide, 0.03, tall - 0.004), (-wide, 0.03, tall - 0.004))]
        p.poly(v, "chrome", clear), p.poly([(x * 0.98, y * 0.98, z) for x, y, z in v[::-1]], "chrome", clear)


def mothers(p: Mesh, rng: np.random.Generator) -> None:
    """Her place, laid; what they saved her under foil; and a star, the best one, with a card."""
    mat = srgb("#2a5a3c", "cloth_plain")
    p.bevel_box((-0.225, -0.155, -0.003), (0.225, 0.155, 0.005), 0.0025, "cloth_plain", mat)
    for x in (-0.14, -0.07, 0, 0.07, 0.14):
        level(p, x - 0.0012, -0.145, x + 0.0012, 0.145, 0.0055, "cloth_plain", dim(mat, 0.6))
    for y in (-0.07, 0, 0.07):
        level(p, -0.215, y - 0.0012, 0.215, y + 0.0012, 0.0055, "cloth_plain", dim(mat, 0.6))
    # Fork and napkin at the left, knife at the right
    with at(p, (-0.178, -0.005, 0.0055), 2):
        p.poly([(-0.034, -0.095, 0.0008), (0.034, -0.095, 0.0008), (0.034, 0.095, 0.0008), (-0.034, 0.095, 0.0008)], "paper", ink("#b8302c"))
    with at(p, (0.172, -0.005, 0.0055), -3):
        loft(p, [(0, -0.1, 0.004), (0, -0.097, 0.004), (0, -0.06, 0.0042), (0, -0.004, 0.0042), (0, 0.003, 0.004)], [0.0025, 0.0066, 0.0062, 0.0048, 0.0042], [0.003, 0.0062, 0.0066, 0.005, 0.0038], "chrome", PLAIN, sides=10)
        blade = [(-0.0042, 0.0), (0.0042, 0.0), (0.0062, 0.012), (0.0085, 0.05), (0.0078, 0.085), (0.003, 0.101), (-0.0035, 0.108), (-0.0052, 0.1), (-0.0052, 0.012)]
        loops(p, [np.array([(x, y, 0.003) for x, y in blade]), np.array([(x * 0.92, 0.054 + (y - 0.054) * 0.985, 0.0038) for x, y in blade])], "chrome", (0.62, 0.62, 0.64, 0), smooth=False, cap=True)
    with at(p, (0.185, 0.185, 0)):  # upside down, as they do so that no dust falls in
        glass(p)
    with at(p, (-0.175, 0.2, 0), 14):  # folded once, standing: her name for her, and a heart
        for s in (-1, 1):
            p.poly([(-0.045, s * 0.022, 0), (0.045, s * 0.022, 0), (0.045, 0, 0.068), (-0.045, 0, 0.068)][::-s], "paper", (1, 0.96, 0.86, 0))
            p.poly([(-0.045, s * 0.021, 0), (0.045, s * 0.021, 0), (0.045, 0, 0.067), (-0.045, 0, 0.067)][::s], "paper", (0.8, 0.76, 0.68, 0))
        with at(p, (0, -0.0225, 0), pitch=-17.9):
            write(p, "MOM", 0, 0.034, 0.02, ink("#b01c28"), -0.0006, 0.17, 0.08, rng, middle=True)
            write(p, "*", -0.002, 0.008, 0.02, ink("#b01c28"), -0.0006, 0.2)
    with at(p, (-0.055, 0.205, 0)):  # iced twice over
        level(p, -0.045, -0.045, 0.045, 0.045, 0.0012, "paper", (0.95, 0.93, 0.88, 0))
        with at(p, (0, 0, 0.002), 9), at(p, pitch=-90):
            biscuit(p, "star", 0.04, "#c9b48c", "#c02a30")


def on_the_table(a: Asset) -> None:
    """Its middle is the box, and what lies round that is laid out as somebody lays things out who cannot wait."""
    p, rng = a.near, np.random.default_rng(96)
    with at(p, (TX, TY, TZ)):
        with at(p, (0.13, -0.11, 0), -101):
            videobox(p)
        with flatly(p, -0.285, 0.135, 0, -97):
            manual(p)
        with flatly(p, -0.285, -0.2, 0.0012, -79):
            warranty(p)
        with at(p, (-0.255, -0.215, 0.0065), 24):  # the pen, where the date stops
            p.tube([(-0.071, 0, 0), (-0.0695, 0, 0), (0.05, 0, 0), (0.062, 0, 0), (0.068, 0, -0.001)], [0.0025, 0.0042, 0.0042, 0.003, 0.0006], "plastic", 10, srgb("#24407a", "plastic"))
            p.box((-0.07, -0.001, 0.003), (-0.03, 0.001, 0.0062), "chrome")
        with flatly(p, -0.27, -0.44, 0.0012, -112):
            labels(p)
        with at(p, (0.285, 0.185, 0), -68):
            charger(p)
        # Its lead goes over the edge and along to the socket in the wall
        with on(p, "E", RIGHT - TX, 1.0 - TY, 0.3 - TZ):
            end = plugged(p, False)
        flex(p, [p.world((0.345, 0.16, 0.012)), p.world((0.41, 0.14, 0.004)), p.world((0.4475, 0.12, 0.0042)), p.world((0.466, 0.1, -0.05)), (3.09, 1.72, 0.33), (3.2, 1.55, 0.012), (3.45, 1.22, 0.006), (3.66, 1.04, 0.1), (3.69, 1.0, 0.24), end], r=0.003, sides=4)
        # The strap to hang it round one's neck, still kinked from its bag
        red, dark = srgb("#a02420", "cloth_plain"), srgb("#1c1c22", "cloth_plain")
        ribbon(p, [(0.33, -0.36, 0.004), (0.36, -0.5, 0.012), (0.26, -0.62, 0.02), (0.1, -0.6, 0.004), (0.02, -0.5, 0.016), (-0.07, -0.55, 0.02), (-0.06, -0.67, 0.006), (0.06, -0.69, 0.012), (0.17, -0.65, 0.004)], 0.034, "cloth_plain", (dark, red, dark),
               [(0, 0, 1), (0.6, 0, 0.8), (0, 0.5, 0.8), (0, 0, 1), (0.7, 0.3, 0.6), (0.5, 0.2, 0.8), (0, 0, 1), (0, -0.4, 0.9), (0, 0, 1)], 3)
        for x, y, yaw in ((0.327, -0.345, 100), (0.185, -0.645, 10)):
            with at(p, (x, y, 0.005), yaw):
                p.tube([(0.02 * math.cos(q), 0.013 * math.sin(q), 0) for q in np.linspace(0, 6.283, 17)], 0.0022, "chrome", 6, caps=False)
        with at(p, (-0.36, -0.02, 0)):  # what she ate while reading
            with at(p, (0.0, 0.0, 0.001), 40), at(p, pitch=-90):
                biscuit(p, "round", 0.036, "#d8d0c0", "#1f7a3a")
            for i in range(6):
                x, y = float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05))
                level(p, x, y, x + 0.005, y + 0.004, 0.0015, "paint", srgb("#9a6230"))
        with at(p, (-0.02, 0.57, 0.0065), 178):
            mothers(p, rng)
        for x, hue, k in ((0.385, "#d8d4c8", 1.0), (0.37, "#b8302c", 0.94)):  # salt and pepper, two small houses
            with at(p, (x, -0.02 if k == 1 else 0.05, 0), 20 * k, scale=k):
                p.box((-0.018, -0.018, 0), (0.018, 0.018, 0.045), "trim", srgb(hue, "trim"), skip="bt")
                for s in (-1, 1):
                    p.poly([(s * 0.022, -0.02, 0.043), (s * 0.022, 0.02, 0.043), (0, 0.02, 0.072), (0, -0.02, 0.072)][::s], "trim", srgb("#7a2a26" if k == 1 else "#d8d4c8", "trim"))
                    p.poly([(-0.018, s * 0.018, 0.045), (0.018, s * 0.018, 0.045), (0, s * 0.018, 0.07)][::-s], "trim", srgb(hue, "trim"))


def fork(p: Mesh) -> None:
    """Lying on its back along y, its tines to +y, 0.184 long. Hers is laid by tonight.py."""
    loft(p, [(0, -0.092, 0.0028), (0, -0.0885, 0.0028), (0, -0.06, 0.0026), (0, -0.012, 0.0062), (0, 0.022, 0.0062), (0, 0.036, 0.004), (0, 0.047, 0.0036)], [0.002, 0.0064, 0.0052, 0.0028, 0.0034, 0.0108, 0.0112], [0.0012, 0.002, 0.0022, 0.0026, 0.002, 0.0015, 0.0014], "chrome", PLAIN)
    for x in (-0.0092, -0.0031, 0.0031, 0.0092):
        loft(p, [(x, 0.045, 0.0036), (x, 0.062, 0.0032), (x, 0.082, 0.0046), (x, 0.092, 0.0072)], [0.002, 0.0017, 0.0015, 0.0006], [0.0014, 0.0014, 0.0013, 0.0006], "chrome", PLAIN, sides=5, fine=2)


def saved(p: Mesh) -> None:
    """What they saved her: a plate, and foil pinched down round it. tonight.py lays it, for it does not stay."""
    p.lathe([(0.075, 0), (0.127, 0.015), (0.1305, 0.0185), (0.129, 0.0205), (0.12, 0.018)], "glaze", 24, tint=srgb("#cdc7b6", "glaze"))
    foil(p, np.random.default_rng(96))


# --- The walls round it
def telephone(p: Mesh) -> None:
    """On the wall at the origin, the receiver at its left; the floor lies 1.38 below."""
    t = srgb("#4a2c1c", "plastic")
    soft(p, (-0.052, -0.05, -0.108), (0.052, 0, 0.108), 0.013, "plastic", t, "k")
    soft(p, (-0.009, -0.0545, -0.096), (0.045, -0.049, 0.031), 0.003, "plastic", dim(t, 0.72), "k")
    for i in range(12):
        x, z = 0.0025 + 0.0155 * (i % 3), 0.012 - 0.0245 * (i // 3)
        p.add(np.array([(x + sx * w, y, z + sz * w * 1.2) for w, y in ((0.0062, -0.0545), (0.0052, -0.0595)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], "plastic", ENAMEL)
        quad(p, x - 0.0016, z - 0.0025, x + 0.0016, z + 0.0028, "plastic", BLACK, -0.0597)
    quad(p, -0.006, 0.05, 0.042, 0.075, "paper", ink("#d8d0b8"), -0.0506)  # numbers one may need
    lines(p, -0.002, 0.038, 0.066, 3, 0.006, "#8a2a24", -0.0512)
    p.tube(bend([(-0.03, -0.058, -0.1), (-0.032, -0.084, -0.068), (-0.033, -0.096, 0.0), (-0.032, -0.084, 0.068), (-0.03, -0.058, 0.1)], 2), [0.019, 0.022, 0.0215, 0.0145, 0.0125, 0.0145, 0.0215, 0.022, 0.019], "plastic", 14, dim(t, 1.08))
    for z in (-0.082, 0.082):
        with at(p, (-0.031, -0.066, z), pitch=-70 if z < 0 else -110):
            p.lathe([(0.0225, 0.0), (0.0225, 0.012), (0.017, 0.016)], "plastic", 18, tint=dim(t, 0.9))
    # Its cord, a true spiral that has been stretched as far as the sink and never quite went back
    way = bend([(-0.03, -0.058, -0.112), (-0.036, -0.062, -0.2), (-0.06, -0.066, -0.45), (-0.062, -0.07, -0.68), (-0.03, -0.07, -0.79), (0.012, -0.066, -0.76), (0.034, -0.056, -0.55), (0.03, -0.044, -0.28), (0.022, -0.03, -0.112)], 6)
    p.tube(coil(58, 0.0088, way, 6), 0.0025, "plastic", 3, dim(t, 1.25), caps=False)


def calendar(p: Mesh, rng: np.random.Generator) -> None:
    """December, on thin paper that has hung a year by the stove. N is for nights."""
    w, tall, up = 0.27, 0.215, 0.165
    for i, c in enumerate((0.003, 0.01)):  # what is left of the leaves behind: January shows at a corner
        with at(p, (0.002 - 0.003 * i, -0.0005 - 0.0012 * i, (0.006 - tall) / 2), roll=0.6 - 0.8 * i):
            page(p, w - 0.004, tall + 0.004, (0.88, 0.85, 0.76, 0), ((1 - 2 * i, -1, c),), 3, 3)
    p.box((-w / 2, -0.0045, 0.006), (w / 2, 0, 0.006 + up), "paper", (0.95, 0.92, 0.84, 0), skip="k")
    with at(p, (0, 0, 0.006 + up / 2)):
        hang(p, "prints", "barn", w - 0.014, up - 0.014, -0.0049)
    q = np.linspace(-w / 2 + 0.01, w / 2 - 0.01, 16)
    for x in q:  # the wire that holds it together
        quad(p, x - 0.0008, 0.0, x + 0.0008, 0.0125, "metal", (0.16, 0.16, 0.16, 0), -0.0058)
    with at(p, (0, -0.0032, (0.004 - tall) / 2)):
        lift = page(p, w, tall + 0.004, (1, 0.97, 0.9, 0), ((-1, -1, 0.034), (1, -1, 0.012)), 6, 6)
        first = mark(p)
        with at(p, (0, 0, (tall - 0.004) / 2)):
            write(p, "DECEMBER", 0, -0.019, 0.0145, ink("#a02020"), -0.0003, 0.13, middle=True)
            cw, ch, top = w / 7, 0.036, -0.028
            for i in range(6):
                stroke(p, np.linspace((-w / 2 + 0.001, top - ch * i), (w / 2 - 0.001, top - ch * i), 7), 0.0008, ink("#8a867c"), -0.0003, uneven=0)
            for i in range(1, 7):
                stroke(p, np.linspace((-w / 2 + cw * i, top - ch * 5), (-w / 2 + cw * i, top), 6), 0.0008, ink("#8a867c"), -0.0003, uneven=0)
            for day in range(1, 32):  # the first is a Sunday
                x, z = -w / 2 + cw * ((day - 1) % 7), top - ch * ((day - 1) // 7)
                write(p, str(day), x + 0.0028, z - 0.0085, 0.006, ink("#a02020" if day % 7 == 1 or day == 25 else "#3a3a3a"), -0.0004, 0.13)
                if day in (3, 4, 5, 9, 10, 16, 17, 18, 23, 24, 25):
                    write(p, "N", x + 0.016, z - 0.029, 0.0145, ink("#24407a"), -0.0004, 0.1, 0.12, rng)
                elif day < 23:  # crossed off
                    stroke(p, np.array([(x + 0.007, z - 0.031), (x + 0.02, z - 0.02), (x + 0.034, z - 0.007)]) + rng.normal(0, 0.0012, (3, 2)), 0.0014, ink("#6a6a72"), -0.0004, day)
            x, z = -w / 2 + cw * 2.52, top - ch * 3.52
            for turn, r in ((0, 1.0), (0.35, 1.1)):  # twice round, in red
                stroke(p, np.array([(x + r * 0.021 * math.cos(q_ + turn), z + r * 0.0185 * math.sin(q_ + turn)) for q_ in np.linspace(0, 6.7, 15)]), 0.0019, ink("#c01c1c"), -0.0007 - 0.0002 * turn, 3)
        bent(p, first, lift)
    ball(p, (0, -0.007, 0.163), 0.005, "metal", STEEL, 6, 3)
    with at(p, (w / 2 + 0.03, 0, 0.06)):  # the pencil on its string
        ball(p, (0, -0.003, 0), 0.004, "metal", STEEL, 5, 3)
        p.tube([(0, -0.004, 0.0), (0.002, -0.006, -0.12), (0.001, -0.007, -0.2)], 0.0008, "cloth_plain", 3, ENAMEL, caps=False)
        p.tube([(0.001, -0.007, -0.2), (0.004, -0.007, -0.29), (0.0045, -0.007, -0.305)], [0.0036, 0.0036, 0.0005], "paint", 6, srgb("#c89020"))


def window_dining(a: Asset) -> None:
    """A valance and two short curtains drawn well apart, so that whoever goes by can see the lamp and the table; on the sill the arch of candles."""
    p = a.near
    with on(p, "S", 2.5, 0.18):
        with at(p, (0, -0.08, 0)):
            gingham(p, -0.71, 0.71, 1.84, 2.125, 1.45, 0.064, 0.18, seed=5, both=True)
            for x0, x1, seed in ((-0.72, -0.45, 2), (0.45, 0.72, 7)):
                gingham(p, x0, x1, 0.86, 1.56, 1.75, 0.062, 0.135, 0.026, seed, True)
            for z, r in ((2.125, 0.009), (1.562, 0.006)):
                p.tube([(-0.75, 0, z), (0.75, 0, z)], r, "chrome", 6, BRASS_C, caps=False)
                for s in (-1, 1):
                    ball(p, (s * 0.755, 0, z), r * 1.8, "chrome", BRASS_C, 6, 3)
                    p.tube([(s * 0.735, 0, z), (s * 0.735, 0.08, z)], 0.004, "chrome", 4, BRASS_C, caps=False)
        with at(p, (0.26, 0.02, 0.953)):  # to one side, or it stands before the box
            wood = srgb("#c8b890", "plastic")
            soft(p, (-0.2, -0.028, 0), (0.2, 0.028, 0.016), 0.0045, "oak", PINE, "b")
            t = np.linspace(0.0, math.pi, 23)
            p.tube([(0.185 * math.cos(q), 0, 0.016 + 0.105 * math.sin(q)) for q in t], 0.007, "oak", 8, PINE, caps=False)
            for i in range(7):
                x = -0.18 + 0.06 * i
                z = 0.016 + 0.105 * math.sqrt(max(0.0, 1 - (x / 0.187) ** 2))
                p.lathe([(0.0125, z), (0.0075, z + 0.006), (0.0075, z + 0.05)], "plastic", 12, (x, 0, 0), wood)
                a.bulb("c7", "orange", (x, 0, z + 0.05), (0, 0, 1), string=45)
            deer = [(-0.03, 0), (-0.022, 0), (-0.02, 0.022), (0.004, 0.022), (0.008, 0), (0.015, 0), (0.016, 0.03), (0.024, 0.048), (0.034, 0.05), (0.032, 0.058), (0.022, 0.06), (0.026, 0.076), (0.018, 0.064), (0.008, 0.074), (0.012, 0.058), (0.004, 0.038), (-0.022, 0.038), (-0.031, 0.03)]
            for s in (-1, 1):  # two deer cut out of a board
                with at(p, (s * 0.045, -0.003 * s, 0.015), 0 if s < 0 else 180):
                    slab(p, [(x, z) for x, z in deer], 0.005, "oak", dim(PINE, 0.9), True)
            with at(p, (-1.16, -0.02, -0.653)):
                end = plugged(p, True, "#c8c0a8")
            end = tuple(np.linalg.solve(p.frames[-1], [*end, 1])[:3])
            cable(p, [(-0.2, 0.0, 0.004), (-0.5, -0.01, 0.0045), (-0.83, -0.052, 0.0045), (-0.895, -0.077, 0.003), (-0.915, -0.0845, -0.018), (-0.95, -0.082, -0.3), (-1.08, -0.06, -0.66), (-1.15, -0.045, -0.75), end], 0.0022, srgb("#c8c0a8", "plastic"), 5, 6)


def tray_things(p: Mesh) -> None:
    """In the high chair's frame: rings of cereal, a cup with a spout on its side, the bib over the back."""
    rng = np.random.default_rng(10)
    for _ in range(9):
        x, y = float(rng.uniform(-0.16, 0.12)), float(rng.uniform(-0.32, -0.13))
        p.lathe([(0.0068, 0), (0.0082, 0.0024), (0.0062, 0.0048), (0.0032, 0.0036), (0.0028, 0.001)], "paint", 10, (x, y, 0.782), srgb("#a87838"))
    with at(p, (0.13, -0.2, 0.815), 35), at(p, pitch=88), at(p, (0, 0, 0), 14):
        blue, lid = srgb("#3a7ab0", "plastic"), srgb("#d8d4c4", "plastic")  # a cup for two small hands, its lid screwed on, a spout bitten flat
        p.lathe([(0.0004, -0.0405), (0.0215, -0.04), (0.0245, -0.036), (0.0275, 0.0), (0.0295, 0.0285)], "plastic", 20, tint=blue)
        p.lathe([(0.0296, 0.027), (0.0318, 0.028), (0.0318, 0.0365), (0.0295, 0.0405), (0.018, 0.043), (0.0004, 0.0435)], "plastic", 20, tint=lid)
        loops(p, [raise_(oblong(-a_, -b_ + 0.012, a_, b_ + 0.012, min(a_, b_) * 0.98, 3), z_) for a_, b_, z_ in ((0.014, 0.0105, 0.041), (0.011, 0.0075, 0.047), (0.0098, 0.0055, 0.058), (0.0105, 0.0052, 0.0635), (0.0085, 0.0038, 0.0655))], "plastic", lid, cap=True)
        for s in (-1, 1):  # its two ears
            p.tube(bend([(s * 0.0265, 0, 0.018), (s * 0.041, 0, 0.015), (s * 0.046, 0, -0.004), (s * 0.039, 0, -0.022), (s * 0.0248, 0, -0.024)], 3), 0.0044, "plastic", 8, blue, caps=False)
    # The bib, over the rail of its back
    path = np.array([(0.128, 0.78), (0.146, 0.86), (0.158, 0.955), (0.168, 0.982), (0.186, 0.984), (0.199, 0.965), (0.204, 0.87), (0.206, 0.76)])
    path = bend(path, 3)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    for q, tone in ((1, 1.0), (-1, 0.7)):
        off = 0.0 if q > 0 else 0.0025
        shape = lambda u, v, off=off: np.c_[(u - 0.5) * (0.2 - 0.05 * v) + 0.01 * v, np.interp(v * way[-1], way, path[:, 0]) + 0.004 * np.sin(u * 8) * (v < 0.25) + off * np.where(v < 0.45, 1, -1), np.interp(v * way[-1], way, path[:, 1]) - off * 0.5 + 0.012 * np.cos(u * 2 * math.pi) * (v < 0.05)]
        p.grid(shape if q > 0 else lambda u, v, s=shape: s(1 - u, v), 6, 18, "cloth_plain", dim(srgb("#d8c890", "cloth_plain"), tone))
    p.tube([(-0.09, 0.128, 0.8), (-0.05, 0.1262, 0.794), (0.05, 0.1262, 0.794), (0.09, 0.128, 0.8)], 0.0028, "cloth_plain", 4, srgb("#a83a34", "cloth_plain"), caps=False)


def on_the_walls(a: Asset) -> None:
    p, rng = a.near, np.random.default_rng(31)
    with on(p, "N", 1.24, 3.40, 1.38):
        telephone(p)
    with on(p, "N", 1.585, 3.40, 1.5, roll=-1.0):
        calendar(p, rng)
    # Her plates, and what her mother stitched
    for n, (y, z, r, hue) in enumerate(((1.62, 1.72, 0.115, "#34507a"), (1.32, 1.6, 0.1, "#7a2f34"), (1.62, 1.42, 0.09, "#34507a"))):
        with on(p, "E", RIGHT, y, z), at(p, (0, -0.002, 0), pitch=90):
            painted_plate(p, r, srgb(hue, "glaze"), n)
    with on(p, "W", 1.05, 1.2, 1.55, roll=0.8):
        framed(p, "prints", "sampler", 0.29, 0.39, "oak", dim(PINE, 0.9), 0.024, 0.0)


def dining(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    table_dinette(a)
    on_the_table(a)
    lamp_leaded(a, TX, TY, 1.5)
    with at(p, (3.40, 2.47, 0), -78):
        highchair(a)
        tray_things(p)
    with flatly(p, 3.22, 2.48, 0.0, -101):  # tonight's paper under it, for what he drops
        page(p, 0.4, 0.58, PLAIN, ((1, -1, 0.02), (-1, 1, 0.012)), 4, 5, shows="newspaper")
    window_dining(a)
    on_the_walls(a)
    woven(p, first)
    unseen(p, first, a.lamps)
