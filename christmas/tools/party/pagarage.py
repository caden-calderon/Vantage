"""The garage of the party: a borrowed drum kit on a carpet before the big door, a microphone, ice, and at the other end five hands of cards. Coloured bulbs in the joists light it. Axes of the plan; within `garage` z 0 is the concrete, DROP under the house's floor."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from paplan import DROP, FLOOR, JOISTS, X0, Y0, Y1, G
from pathings import RIM, band, both_sides, glass, hang_line, napkin, tied
from prints import covered, hang
from small import (
    CLEAR,
    LETTERS,
    aimed,
    blob,
    carton,
    eased,
    folded,
    ink,
    pencil,
)
from things import (
    at,
    ball,
    dim,
    disc,
    glow,
    grained,
    light_bulb,
    quad,
    rounded,
    star_points,
    tablecloth,
)
from trees import tinsel_rope
from walls import on, outlet

STEEL: Tint = (0.52, 0.52, 0.50, 0.0)
BRASS = srgb("#b08a40", "chrome")
IRON = srgb("#6a6862", "metal")
ZINC = srgb("#9da09e", "metal")
BLACK = srgb("#17171a", "plastic")
PINE: Tint = (0.60, 0.66, 0.74, 0.0)
GREEN = srgb("#12301c", "plastic")
BRONZE = srgb("#b8924a", "chrome")
HEAD = srgb("#ddd6c4", "plastic")
STUD = X0 + 0.040
"""Face of the studs on the gable."""
UNDER = JOISTS - DROP
"""Under edge of the joists, over the concrete."""


def joist(i: int) -> float:
    """y of the i-th joist's middle, from the street."""
    return Y0 + 0.02 + (Y1 - Y0 - 0.04) * i / 18


def wire(p: Mesh, points: Sequence[Sequence[float]], hue: str | Tint = "#17171a", r: float = 0.0030, sides: int = 6, fine: int = 5, floor: float = 0.0) -> np.ndarray:
    """A lead through points given in the garage's axes whatever frame is current, or as `plugged` and Mesh.world give them (arrays). It never sinks under `floor`."""
    m = np.linalg.inv(p.frames[-1])
    q = [np.asarray(c, float) + (0 if isinstance(c, np.ndarray) else (0, 0, FLOOR + DROP)) for c in points]
    q = eased(p, [m[:3, :3] @ c + m[:3, 3] for c in q], fine, FLOOR + DROP + floor + r + CLEAR)
    p.tube(q, r, "plastic", sides, srgb(hue, "plastic") if isinstance(hue, str) else hue, caps=False)
    return q


def turned(p: Mesh, prof: Sequence[tuple[float, float]], mat: str, sides: int = 16, where: Sequence[float] = (0, 0, 0), tint: Tint | np.ndarray = PLAIN) -> None:
    """Mesh.lathe, but an end that runs to a point on the axis is closed with single triangles."""
    q, one = list(prof), np.ndim(tint) == 1
    ends = [e for e, k in ((0, 0), (1, -1)) if q[k][0] <= 0.0005 and one and len(q) > 2]
    p.lathe(q[1 if 0 in ends else 0 : -1 if 1 in ends else None], mat, sides, tuple(where), tint)  # type: ignore[arg-type]
    a = np.arange(sides) / sides * 2 * math.pi
    for e in ends:
        (r, z), tip = (q[-2], q[-1]) if e else (q[1], q[0])
        v = np.vstack([np.c_[r * np.cos(a), r * np.sin(a), np.full(sides, z)], [(0, 0, tip[1])]]) + np.asarray(where, float)
        p.add(v, [(i, (i + 1) % sides, sides)[:: 1 if e else -1] for i in range(sides)], mat, tint, smooth=True)


def lettered(p: Mesh, text: str, tall: float, y: float, dye: Tint, pen: float = 0.17, mat: str = "plastic") -> float:
    """Capitals standing on z 0 from x 0 to the right; gives how wide they came out."""
    k, x, v = tall / 6, 0.0, []
    for ch in text:
        for line in LETTERS.get(ch, ()):
            for a, b in pairwise(line):
                u, w = np.array([x + a[0] * k, a[1] * k]), np.array([x + b[0] * k, b[1] * k])
                e = (w - u) / max(np.linalg.norm(w - u), 1e-9) * pen * tall / 2
                n = np.array([-e[1], e[0]])
                y -= 0.00001
                v += [(c[0], y, c[1]) for c in (u - e - n, w + e - n, w + e + n, u - e + n)]
        x += 5.7 * k * (0.62 if ch in "I 1" else 1)
    p.add(np.array(v), [range(4 * i, 4 * i + 4) for i in range(len(v) // 4)], mat, dye)
    return x - 1.7 * k


def label(p: Mesh, text: str, tall: float = 0.0095, dye: str = "#1a1a1d", back: bool = False) -> None:
    """His plastic tape, letters pressed up white out of it; middle at the origin, on a face at y 0."""
    k = tall * 0.56 / 6
    wide = sum(5.7 * k * (0.62 if ch in "I 1" else 1) for ch in text) - 1.7 * k
    half = wide / 2 + tall * 0.45
    p.box((-half, -0.0007, -tall / 2), (half, 0.0, tall / 2), "plastic", srgb(dye, "plastic"), skip="" if back else "k")
    with at(p, (-wide / 2, 0, -tall * 0.28)):
        lettered(p, text, tall * 0.56, -0.0009, (0.95, 0.95, 0.92, 0))


# --- The bones of the wall
def timber(p: Mesh) -> None:
    """Two by fours on the gable, sixteen inches apart, a sole plate under them and a double one over; where the big door's track runs back a notch is cut in each."""
    first = len(p.faces)
    p.box((X0, 0.33, 0), (STUD, Y1, 0.038), "oak", dim(PINE, 0.8), skip="lb")
    p.box((X0, 0.05 + Y0, UNDER - 0.076), (STUD, Y1, UNDER), "oak", dim(PINE, 0.86), skip="lt")
    p.poly([(STUD + 0.0004, 0.24, UNDER - 0.0385), (STUD + 0.0004, Y1, UNDER - 0.0385), (STUD + 0.0004, Y1, UNDER - 0.0365), (STUD + 0.0004, 0.24, UNDER - 0.0365)], "oak", dim(PINE, 0.25))
    for i in range(18):
        y = 0.62 + 0.41 * i
        t = dim(PINE, 0.92 + 0.10 * math.sin(i * 2.7))
        cuts = [(0.038, 2.150), (2.210, UNDER - 0.076)] if y < 2.6 else [(0.038, UNDER - 0.076)]
        for a, b in cuts:
            p.box((X0, y - 0.019, a), (STUD, y + 0.019, b), "oak", t, skip="lbt" if len(cuts) == 1 else "lb" if a < 1 else "lt")
    grained(p, first)


# --- The bulbs
HUES = ("amber", "red", "white", "green", "amber", "blue", "white", "red", "green", "amber", "pink", "white", "green")
STAGE = ("white", "amber", "white", "red", "amber", "white", "green", "amber", "white", "pink", "amber", "white", "blue")
"""Over the drums more of the clear and the yellow ones: he sorted them so, for the light."""
SHAFT = (0.307, 2.222)
"""y and height of the front of the big door's spring: joist -1 in RUNS. There the string is tied along it, so that its bulbs hang close before the door."""
RUNS: dict[str, tuple[tuple[float, int], ...]] = {
    # From the board by the kitchen door: x and joist of each hook
    "CARDS": ((-6.70, 10), (-7.55, 12), (-9.72, 13), (-8.30, 15), (-6.80, 16)),
    "ICE": ((-6.84, 9), (-8.45, 10), (-9.80, 11), (-9.80, 8)),
    "DRUMS": ((-6.76, 9), (-8.25, 7), (-9.78, 5), (-8.45, 3), (-6.92, 1), (-7.16, -1), (-8.40, -1), (-9.66, -1)),
}
BOARD = (G, 4.02, 1.42)


def hook(p: Mesh, x: float, y: float) -> None:
    """A brass cup hook, screwed up into a joist."""
    t = np.linspace(math.pi / 2, -math.pi * 1.05, 6)
    q = [(0, 0, 0.004), *(np.c_[0.0085 * np.cos(t), 0 * t, -0.0185 + 0.0085 * np.sin(t)])]
    with at(p, (x, y, UNDER), 90):
        p.tube(q, 0.0018, "chrome", 3, BRASS, caps=False)


def strings(a: Asset) -> None:
    """Three runs of C9, hung on cup hooks under the joists. Each comes from its own switch, and its lead says so."""
    p, own = a.near, np.random.default_rng(77)
    for k, (name, hooks) in enumerate(RUNS.items()):
        pts = [(x, joist(i), UNDER - 0.0245) if i >= 0 else (x, *SHAFT) for x, i in hooks]
        for (x, i), q in zip(hooks, pts, strict=True):
            if i >= 0:
                hook(p, x, q[1])
            else:  # a twist of wire round the shaft
                t = np.linspace(0, 2 * math.pi, 9)
                p.tube(np.c_[np.full(9, x), 0.270 + 0.0375 * np.cos(t), 2.240 + 0.0365 * np.sin(t)], 0.0016, "plastic", 3, srgb("#d8d2c0", "plastic"), caps=False)
        way: list[np.ndarray] = []
        for i, (b, c) in enumerate(pairwise(pts)):
            long = math.dist(b, c)
            q = hang_line(b, c, 0.30 if hooks[i][1] < 0 else (0.17, 0.21, 0.18, 0.23)[(i + k) % 4] * long / 1.7, max(6, round(long / 0.185)))
            way += list(q if i == 0 else q[1:])
        end = way[-1]
        way += [end + (0.004, 0.0, -0.05), end + (-0.006, 0.01, -0.13)]
        line = np.array(way)
        p.tube(line, 0.0034, "plastic", 4, GREEN, caps=False)
        with at(p, tuple(line[-1]), 30):  # the end of a run has a socket for the next
            p.bevel_box((-0.0125, -0.007, -0.030), (0.0125, 0.007, 0.004), 0.003, "plastic", GREEN)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        every = 0.262 if name == "DRUMS" else 0.305
        for i in range(int((run[-1] - 0.2) / every)):
            s = 0.16 + every * i
            c = np.array([np.interp(s, run, line[:, j]) for j in range(3)])
            d = np.array([float(own.normal(0, 0.24)), float(own.normal(0, 0.24)), -1.0])
            d /= np.linalg.norm(d)
            with aimed(p, tuple(c), tuple(d)):
                turned(p, [(0.0098, -0.0055), (0.0124, 0.0285), (0.0095, 0.0312)], "plastic", 7, tint=GREEN)
            hue = ("red", "green", "blue", "amber", "blue", "red", "green")[i % 7] if name == "DRUMS" and c[1] < 0.33 else (STAGE if name == "DRUMS" else HUES)[(i * 5 + k * 4) % 13]
            a.bulb("c9", hue, c + d * 0.030, d, string=210 + k, dead=(i, k) == (4, 0))


def switches(a: Asset) -> None:
    """What the man with the railways made for them one summer: varnished oak, four toggles, a socket over each, all of it labelled. The last is spare."""
    p = a.near
    names = (*RUNS, "SPARE")
    with on(p, "E", *BOARD):
        first = len(p.faces)
        soft(p, (-0.20, -0.020, -0.105), (0.20, 0, 0.125), 0.004, "oak", (0.62, 0.52, 0.42, 0), "k")
        grained(p, first)
        for x in (-0.188, 0.188):
            for z in (-0.093, 0.113):
                with at(p, (x, -0.020, z), pitch=90):
                    turned(p, [(0.0042, 0), (0.0036, 0.0014), (0.0004, 0.0018)], "chrome", 7, tint=BRASS)
        starts = []
        for i, name in enumerate(names):
            x = -0.135 + 0.09 * i
            with at(p, (x, -0.020, 0.060), pitch=90):  # a round socket of brown bakelite
                brown = srgb("#3a2118", "plastic")
                turned(p, [(0.0255, 0), (0.0250, 0.007), (0.0225, 0.0095), (0.0005, 0.0095)], "plastic", 18, tint=brown)
                if i == 3:
                    for s in (-1, 1):
                        p.box((s * 0.0062 - 0.0011, -0.0045, 0.0094), (s * 0.0062 + 0.0011, 0.0045, 0.0097), "plastic", (0.01, 0.01, 0.01, 0), skip="b")
            if i < 3:
                p.box((x - 0.0115, -0.047, 0.050), (x + 0.0115, -0.029, 0.075), "plastic", GREEN, skip="k")
                starts.append(p.world((x, -0.038, 0.074)))
            with at(p, (x, -0.020, -0.012), pitch=90):
                turned(p, [(0.0125, 0.0008), (0.0078, 0.0018), (0.0078, 0.0080), (0.0005, 0.0090)], "chrome", 12, tint=STEEL)
            up = 1 if i < 3 else -1
            p.tube([(x, -0.027, -0.012), (x, -0.038, -0.012 + 0.007 * up), (x, -0.047, -0.012 + 0.012 * up)], [0.0026, 0.0034, 0.0044], "chrome", 8, STEEL)
            with at(p, (x, -0.0202, -0.056), roll=(1.2, -0.6, 0.4, -1.5)[i]):
                label(p, name, 0.0115)
        for i, (name, q) in enumerate(zip(RUNS, starts, strict=True)):  # up the wall side by side, a flag on each
            x0, i0 = RUNS[name][0]
            y = BOARD[1] + 0.135 - 0.09 * i
            u = (joist(10) - 0.03, 3.990, 3.960)[i]
            path = [q, (G - 0.034, y, 1.54), (G - 0.012, y * 0.62 + u * 0.38, 1.64), (G - 0.0065, u, 1.80), (G - 0.0065, u, 2.60), (G - 0.05, joist(i0) + 0.012, UNDER - 0.05), (x0, joist(i0), UNDER - 0.0245)]
            wire(p, path, GREEN, 0.0034, 4, 4)
            for z in (1.86, 2.55):  # staples
                with at(p, (-(u - BOARD[1]), 0, z - BOARD[2])):
                    p.tube([(-0.006, 0, 0), (-0.006, -0.0105, 0), (0.006, -0.0105, 0), (0.006, 0, 0)], 0.0009, "chrome", 4, STEEL, caps=False)
            flag = 5.7 * 0.0115 * 0.56 / 6 * len(name) / 2 + 0.006
            with at(p, (-(u - BOARD[1]) + (flag if i == 2 else -flag), -0.0102, (0.52, 0.52, 0.585)[i])):  # folded round it
                label(p, name, 0.0115, back=True)
    outlet(p, "E", G, 4.02, 0.58)
    with on(p, "E", G, 4.02, 0.58):
        q = plug(p, False, "#3a2c20", 1)
    wire(p, [q, (G - 0.03, 4.02, 0.70), (G - 0.012, 4.03, 0.95), (G - 0.010, 4.02, 1.20), (G - 0.010, 4.02, 1.33)], "#3a2c20", 0.0042, 5, 2)


# --- The carpet
WINE, NAVY, SAND, RUST = (srgb(c, "carpet") for c in ("#5e2826", "#2c3142", "#9c8a68", "#7c4a34"))
RUG = (-9.80, 0.36, -7.34, 2.30)
THICK = 0.0075


def rug(p: Mesh) -> None:
    """From their living room of 1959, retired out here: wine and navy with a star in the middle, worn to its warp where one stands to sing and where a stool has been."""
    x0, y0, x1, y1 = RUG
    h = THICK
    worn = lambda x, y: float(np.clip(0.10 + 0.9 * math.exp(-(((x + 8.12) / 0.38) ** 2 + ((y - 1.86) / 0.24) ** 2)) + 0.45 * math.exp(-(((x + 9.1) / 0.35) ** 2 + ((y - 0.75) / 0.3) ** 2)) + 0.4 * math.exp(-((x1 - x) / 0.10) ** 2), 0, 0.85))

    def lay(o: Sequence[tuple[float, float]], z: float, c: Tint) -> None:
        g = np.array([(*(np.array(c[:3]) * (1 + 0.6 * worn(*q)) + np.array([0.07, 0.065, 0.05]) * worn(*q)), 0.0) for q in o])
        p.add(np.array([(x, y, z) for x, y in o]), [range(len(o))], "carpet", np.clip(g, 0, 1))

    def border(d0: float, d1: float, c: Tint) -> None:
        o = [(x0 + d0, y0 + d0), (x1 - d0, y0 + d0), (x1 - d0, y1 - d0), (x0 + d0, y1 - d0)]
        i = [(x0 + d1, y0 + d1), (x1 - d1, y0 + d1), (x1 - d1, y1 - d1), (x0 + d1, y1 - d1)]
        for k in range(4):
            n = 6 if k % 2 == 0 else 5
            mix = lambda q, w, k=k: (q[k][0] + (q[(k + 1) % 4][0] - q[k][0]) * w, q[k][1] + (q[(k + 1) % 4][1] - q[k][1]) * w)
            for s in range(n):
                lay([mix(o, s / n), mix(o, (s + 1) / n), mix(i, (s + 1) / n), mix(i, s / n)], h, c)

    for d0, d1, c in ((0, 0.045, NAVY), (0.045, 0.065, SAND), (0.065, 0.235, NAVY), (0.235, 0.255, SAND), (0.255, 0.285, RUST)):
        border(d0, d1, c)
    n, m, d = 9, 7, 0.285
    for j in range(m):
        for i in range(n):
            u, w = ([a + d + (b - a - 2 * d) * (k + e) / q for e in (0, 1)] for a, b, k, q in ((x0, x1, i, n), (y0, y1, j, m)))
            lay([(u[0], w[0]), (u[1], w[0]), (u[1], w[1]), (u[0], w[1])], h, dim(WINE, 0.94 + 0.08 * ((i * 7 + j * 5) % 3)))
    e = 0.0004
    star = lambda cx, cy, rx, ry, s, k: [(cx + (rx if i % 2 == 0 else rx * s) * math.cos(i * math.pi / k), cy + (ry if i % 2 == 0 else ry * s) * math.sin(i * math.pi / k)) for i in range(2 * k)]
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    for q, (r, c) in enumerate(((1.0, SAND), (0.965, NAVY), (0.72, SAND), (0.69, RUST), (0.40, SAND), (0.37, NAVY), (0.17, SAND))):
        o = star(*mid, 0.80 * r, 0.56 * r, 0.80, 8)
        for i in range(len(o)):
            lay([mid, o[i], o[(i + 1) % len(o)]], h + e * (q + 1), c)
    for sx in (-1, 1):  # quarters of the same star in the field's corners, small flowers between
        for sy in (-1, 1):
            c = (x0 + d if sx < 0 else x1 - d, y0 + d if sy < 0 else y1 - d)
            for r, t, z in ((0.34, SAND, 1), (0.32, NAVY, 2), (0.17, RUST, 3)):
                o = [c, *((c[0] - sx * r * k * math.cos(g), c[1] - sy * r * k * math.sin(g)) for g, k in zip(np.linspace(0, math.pi / 2, 9), (1, 0.8) * 5, strict=False))]
                for i in range(1, len(o) - 1):
                    lay([o[0], *(o[i : i + 2] if sx * sy > 0 else o[i + 1 : i - 1 : -1] if i > 1 else [o[2], o[1]])], h + e * z, t)
    spots = [(mid[0] + sx * u, mid[1] + sy * w) for u, w in ((0.0, 0.62), (0.30, 0.61), (0.58, 0.47), (0.78, 0.22), (0.90, 0.0)) for sx in (-1, 1) for sy in (-1, 1) if not (u == 0 and sx > 0) and not (w == 0 and sy > 0)]
    for x, y in spots:
        lay(star(x, y, 0.045, 0.045, 0.45, 4), h + e, SAND)
    wx, wy = x1 - x0 - 0.30, y1 - y0 - 0.30
    many = 30
    for k in range(many):
        s = (k + 0.5) / many * 2 * (wx + wy)
        q = (x0 + 0.15 + s, y0 + 0.15) if s < wx else (x1 - 0.15, y0 + 0.15 + s - wx) if s < wx + wy else (x1 - 0.15 - (s - wx - wy), y1 - 0.15) if s < 2 * wx + wy else (x0 + 0.15, y1 - 0.15 - (s - 2 * wx - wy))
        lay(star(*q, 0.066, 0.066, 0.40, 4), h + e, RUST if k % 2 else SAND)
        lay(star(*q, 0.030, 0.030, 0.6, 4), h + 2 * e, NAVY)
    p.box((x0, y0, 0.0005), (x1, y1, h), "carpet", dim(NAVY, 0.8), skip="bt")
    rng, v, f = np.random.default_rng(3), [], []
    for x, s in ((x0, -1), (x1, 1)):  # its fringe, at the two short ends
        for y in np.arange(y0 + 0.006, y1, 0.024):
            b, dy, long = len(v), float(rng.normal(0, 0.009)), float(rng.uniform(0.032, 0.052))
            v += [(x, y - 0.0046, 0.005), (x, y + 0.0046, 0.005), (x + s * long, y + dy + 0.003, 0.0016), (x + s * long, y + dy - 0.003, 0.0016)]
            f.append((b + 3, b + 2, b + 1, b)[:: 1 if s > 0 else -1])
    p.add(np.array(v), f, "carpet", srgb("#b8a888", "carpet"))


# --- The drums
KIT, KIT_TURN = (-8.76, 1.42, THICK + 0.0022), 160.0
"""Where the bass drum's middle stands, and the way it looks: to whoever comes in from the kitchen."""
RED = srgb("#a01c26", "tinsel")
SHELL = "tinsel"


def wing(p: Mesh, where: Sequence[float], way: Sequence[float], k: float = 1.0) -> None:
    """A wing nut on its bolt."""
    with aimed(p, where, way), at(p, scale=k):
        turned(p, [(0.0064, 0), (0.0045, 0.010), (0.0030, 0.0105), (0.0028, 0.0165)], "chrome", 7, tint=STEEL)
        for s in (-1, 1):
            o = [(0.004, 0.001), (0.013, 0.004), (0.0175, 0.012), (0.014, 0.0165), (0.009, 0.013), (0.004, 0.009)]
            for y, turn in ((-0.0013, 1), (0.0013, -1)):
                p.poly([(s * x, y, z) for x, z in o][:: turn * s], "chrome", STEEL)


def stand(p: Mesh, r: float, hub: float, top: float, turn: float = 90.0, pipe: float = 0.0105, thin: float = 0.0) -> None:
    """The lower half of any of his stands: a pipe on three legs, each braced from a collar under it, on rubber feet; from half way up a thinner pipe, held by a wing nut."""
    neck = (hub + top) * 0.5 if thin else top
    p.tube([(0, 0, 0.055), (0, 0, neck)], pipe, "chrome", 12, STEEL, caps=False)
    if thin:
        p.tube([(0, 0, neck), (0, 0, top)], thin, "chrome", 12, STEEL, caps=False)
        turned(p, [(pipe, neck - 0.035), (pipe + 0.004, neck - 0.032), (pipe + 0.004, neck), (thin, neck + 0.002)], "chrome", 12, tint=STEEL)
        wing(p, (pipe + 0.003, 0, neck - 0.016), (1, 0, 0))
    for z, h in ((hub, 0.030), (0.066, 0.018)):
        turned(p, [(pipe, z - h / 2), (pipe + 0.0055, z - h / 2 + 0.002), (pipe + 0.0055, z + h / 2 - 0.002), (pipe, z + h / 2)], "chrome", 12, tint=STEEL)
    for k in range(3):
        c, s = math.cos(math.radians(turn + 120 * k)), math.sin(math.radians(turn + 120 * k))
        foot, head = np.array((c * r, s * r, 0.012)), np.array((c * (pipe + 0.005), s * (pipe + 0.005), hub))
        side = np.array((-s, c, 0)) * 0.0065
        for e in (-1, 1):  # two flat irons, a foot between them
            p.tube([head + side * e, foot + (head - foot) * 0.03 + side * 0.55 * e], 0.0033, "chrome", 4, STEEL, caps=False)
        elbow = foot + (head - foot) * 0.46
        p.tube([(c * (pipe + 0.004), s * (pipe + 0.004), 0.066), elbow], 0.0036, "chrome", 4, STEEL, caps=False)
        turned(p, [(0.0125, -0.012), (0.0125, 0.004), (0.0080, 0.013), (0.0004, 0.014)], "rubber", 8, tuple(foot))


def lug(p: Mesh, r: float, ang: float, z0: float, z1: float, rod: tuple[float, float], out: float = 0.0085, nut: bool = True) -> None:
    """A chrome casting on a shell, its tension rod up to the rim."""
    with at(p, yaw=math.degrees(ang)):
        n, h = 4, z1 - z0
        t = np.linspace(-math.pi / 2, math.pi / 2, n)
        rows = [np.c_[r - 0.001 + 0.014 * k * np.cos(t), 0.0085 * k * np.sin(t), np.full(n, z)] for z, k in ((z0, 0.55), (z0 + h * 0.14, 1.0), (z1 - h * 0.14, 1.0), (z1, 0.55))]
        p.add(np.vstack(rows), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(3) for i in range(n - 1)], "chrome", STEEL, smooth=True)
        p.poly(rows[-1], "chrome", STEEL)
        p.poly(rows[0][::-1], "chrome", STEEL)
        lo, hi = rod
        p.tube([(r + out, 0, lo), (r + out, 0, hi)], 0.0024, "chrome", 4, STEEL, caps=False)
        e = 1 if hi > z1 else -1
        if nut:
            p.tube([(r + out, 0, (hi if e > 0 else lo)), (r + out, 0, (hi if e > 0 else lo) + 0.010 * e)], [0.0050, 0.0036], "chrome", 5, STEEL)


def drum(p: Mesh, r: float, h: float, lugs: int, *, sides: int = 38, worn: float = 0.5, low: bool = True, tint: Tint = RED, mat: str = SHELL, one: bool = False) -> None:
    """Standing on its lower rim's height: shell from z 0 to h, a flanged hoop and a skin at both ends, the upper one dulled where the sticks fall. one: a single row of lugs in the middle."""
    turned(p, [(r, 0.0), (r, h)], mat, sides, tint=tint)
    hoop = [(r + 0.002, h - 0.0075), (r + 0.0148, h - 0.0070), (r + 0.0050, h - 0.0035), (r + 0.0050, h + 0.0090), (r + 0.0085, h + 0.0125), (r + 0.0015, h + 0.0005)]
    turned(p, hoop, "chrome", sides, tint=STEEL)
    d = np.array([0.0, 0.5, 1.0])
    prof = [(max(r * 0.998 * (1 - q), 0.0004), h + 0.0012 + 0.0008 * min(1.0, q * 12)) for q in d]
    skin = np.vstack([np.tile(dim(HEAD, 1 - 0.30 * worn * math.exp(-((x / (0.40 * r)) ** 2)) - (0.12 if q == 0 else 0)), (sides + 1, 1)) for q, (x, _) in zip(d, prof, strict=True)])
    turned(p, prof, "plastic", sides, tint=skin)  # type: ignore[arg-type]
    if low:
        turned(p, [(z_r, h - z) for z_r, z in (hoop[1], hoop[3])][::-1], "chrome", sides, tint=STEEL)
        p.poly([(r * math.cos(-g), r * math.sin(-g), -0.0012) for g in np.arange(sides) / sides * 2 * math.pi], "plastic", dim(HEAD, 0.8))
    for k in range(lugs):
        g = 2 * math.pi * (k + 0.5) / lugs
        if one:
            lug(p, r, g, h * 0.30, h * 0.70, (h * 0.5, h + 0.004), 0.0095)
            continue
        lug(p, r, g, h - 0.076, h - 0.030, (h - 0.045, h + 0.004), 0.0095)
        if low:
            lug(p, r, g, 0.030, 0.076, (-0.004, 0.045), 0.0095, False)


def cymbal(p: Mesh, r: float, sides: int = 44, cup: float = 0.055, bow: float = 0.020, high: float = 0.020, seed: int = 0, rings: int = 6, tops: bool = True, under: bool = True) -> None:
    """Hammered and turned bronze, its cup's hole at the origin, hanging down from there: 1.4 mm thick, dull where thumbs were, its grooves catching the light in rings."""
    q = np.array([0.006, cup * 0.45, cup * 0.82, cup * 1.06, *np.linspace(cup * 1.5, r - 0.004, rings), r])
    z = np.interp(q, (0, cup * 0.45, cup * 0.82, cup * 1.06), (0, -0.0025, -0.0105, -high)) - bow * np.clip((q - cup * 1.06) / (r - cup * 1.06), 0, 1) ** 1.35
    a = np.arange(sides + 1) / sides * 2 * math.pi
    own = np.random.default_rng(seed)
    tone = 0.80 + 0.32 * own.random(len(q))
    smear = 1 + 0.05 * np.sin(3 * a + seed) + 0.04 * np.sin(7 * a + 2.1 * seed)
    skin = np.vstack([np.c_[np.outer(smear * k, BRONZE[:3]), np.zeros(sides + 1)] for k in tone])
    if tops:
        turned(p, [*zip(q[::-1], z[::-1], strict=True)], "chrome", sides, tint=np.clip(skin[::-1], 0, 1))  # type: ignore[arg-type]
    if under:
        turned(p, [(q[i], z[i] - 0.0014) for i in (0, 2, 3, len(q) - 1)], "chrome", sides, tint=dim(BRONZE, 0.80))
    turned(p, [(r, z[-1] - 0.0014), (r, z[-1])], "chrome", sides, tint=dim(BRONZE, 1.1))


def stick(p: Mesh, seed: int = 0) -> None:
    """Hickory along x, its middle at the origin, tip toward +x: chewed grey where it met the rims."""
    prof = [(0.0004, -0.2030), (0.0052, -0.2020), (0.0071, -0.1960), (0.0072, 0.0), (0.0070, 0.090), (0.0046, 0.178), (0.0038, 0.1870), (0.0052, 0.1925), (0.0054, 0.1975), (0.0038, 0.2020), (0.0004, 0.2030)]
    wood = np.array([0.74, 0.84, 0.92])
    shade = [0.9, 0.9, 0.82, 0.92, 0.55, 0.92, 1.0, 1.02, 1.0, 0.9, 0.9]
    n = 12
    with at(p, roll=90):
        turned(p, prof, "oak", n, tint=np.vstack([np.tile((*np.clip(wood * k, 0, 1), 0), (n + 1, 1)) for k in shade]))  # type: ignore[arg-type]


def bass(p: Mesh) -> None:
    """Twenty-two inches, on its side, two spurs out against creeping. On its front skin a star by the man who paints signs, for whom a star is one minute's work and took him an evening."""
    r, h, sides = 0.279, 0.36, 46
    with at(p, (0, h / 2, r + 0.0145), pitch=90):
        turned(p, [(r, 0.0), (r, h)], SHELL, sides, tint=RED)
        for s in (0, 1):
            z = lambda v, s=s: h + v if s else -v
            ring = [(r + 0.0015, z(-0.010)), (r + 0.0145, z(-0.009)), (r + 0.0145, z(0.026)), (r + 0.0125, z(0.028)), (r + 0.0015, z(0.027)), (r + 0.0015, z(0.004))]
            turned(p, ring if s else ring[::-1], "car", sides, tint=srgb("#5e1218", "car"))
            turned(p, [(r + 0.0148, z(0.004 if s else 0.014)), (r + 0.0148, z(0.014 if s else 0.004))], SHELL, sides, tint=RED)
        g = np.arange(sides) / sides * 2 * math.pi
        p.poly(np.c_[(r + 0.0015) * np.cos(g), (r + 0.0015) * np.sin(g), np.full(sides, h + 0.0050)], "plastic", HEAD)
        p.poly(np.c_[(r + 0.0015) * np.cos(-g), (r + 0.0015) * np.sin(-g), np.full(sides, -0.0050)], "plastic", dim(HEAD, 0.9))
        k = np.arange(16) / 16 * 2 * math.pi
        disc_ = np.c_[0.045 * np.cos(-k), 0.045 * np.sin(-k), np.full(16, -0.0056)]
        p.poly(disc_, "plastic", dim(HEAD, 0.55))
        for k in range(8):  # claws over the hoops, their rods and T handles
            a = 2 * math.pi * (k + 0.5) / 8
            for s in (0, 1):
                with at(p, (0, 0, h if s else 0), math.degrees(a), scale=(1, 1, 1 if s else -1)):
                    p.box((r + 0.0145, -0.011, -0.014), (r + 0.0185, 0.011, 0.0315), "chrome", STEEL, skip="l")
                    p.box((r + 0.0020, -0.011, 0.0282), (r + 0.0145, 0.011, 0.0315), "chrome", STEEL, skip="r")
                    if not s:  # nobody sees more of these
                        continue
                    p.tube([(r + 0.0225, 0, -0.085), (r + 0.0225, 0, 0.036)], 0.0032, "chrome", 4, STEEL, caps=False)
                    p.tube([(r + 0.0225, -0.017, 0.037), (r + 0.0225, 0.017, 0.037)], 0.0040, "chrome", 5, STEEL)
                    n = 5
                    t = np.linspace(-math.pi / 2, math.pi / 2, n)
                    rows = [np.c_[r - 0.001 + 0.029 * q * np.cos(t), 0.0105 * q * np.sin(t), np.full(n, z)] for z, q in ((-0.125, 0.5), (-0.113, 1.0), (-0.086, 1.0), (-0.074, 0.55))]
                    p.add(np.vstack(rows), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(3) for i in range(n - 1)], "chrome", STEEL, smooth=True)
                    p.poly(rows[-1], "chrome", STEEL)
                    p.poly(rows[0][::-1], "chrome", STEEL)
        # The painter's star. Here y of the drum is up on its front, as z looks at whoever stands before it.
        z0 = h + 0.0054
        ring = lambda q0, q1, z, t: p.add(np.vstack([np.c_[q * np.cos(g), q * np.sin(g), np.full(sides, z)] for q in (q0, q1)]), [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i)[::-1] for i in range(sides)], "paper", t)
        gold, shade, black, blue = (srgb(c, "paper") for c in ("#d2a23a", "#8a5c18", "#1c1a1c", "#27406e"))
        ring(0.232, 0.238, z0, blue)
        ring(0.226, 0.2275, z0, gold)
        o = star_points(0.168)
        with at(p, (0.007, -0.008, z0)):  # its shadow, down to the right
            for i in range(10):
                p.poly([(0, 0, 0), (*o[i], 0), (*o[(i + 1) % 10], 0)], "paper", black)
        for i in range(10):  # ten facets, one side of each ray in the light
            p.poly([(0, 0, z0 + 0.0003), (*o[i], z0 + 0.0003), (*o[(i + 1) % 10], z0 + 0.0003)], "paper", gold if i % 2 else shade)
        for i in range(5):  # a thin white line on every bright edge, by a steady hand
            b, c = np.array(o[2 * i]) * 0.955, np.array(o[(2 * i - 1) % 10]) * 0.95
            w = np.array((-(c - b)[1], (c - b)[0])) / np.linalg.norm(c - b) * 0.0012
            p.poly([(*(b - w), z0 + 0.0006), (*(b + w), z0 + 0.0006), (*(c + w), z0 + 0.0006), (*(c - w), z0 + 0.0006)][::-1] if np.cross(c - b, w) < 0 else [(*(b - w), z0 + 0.0006), (*(c - w), z0 + 0.0006), (*(c + w), z0 + 0.0006), (*(b + w), z0 + 0.0006)], "paper", (0.95, 0.92, 0.82, 0))
        for i in range(5):  # a small diamond between each two rays
            t = math.pi / 2 + (i + 0.5) * 2 * math.pi / 5
            c, u, w = 0.172 * np.array((math.cos(t), math.sin(t))), np.array((math.cos(t), math.sin(t))) * 0.018, np.array((-math.sin(t), math.cos(t))) * 0.008
            p.poly([(*(c + q), z0) for q in (u, w, -u, -w)], "paper", srgb("#a02228", "paper"))
    for s in (-1, 1):  # spurs
        root, tip = np.array((s * 0.245, -0.115, 0.170)), np.array((s * 0.365, -0.215, 0.010))
        with aimed(p, tuple(root), (s, -0.2, -0.25)):
            turned(p, [(0.019, -0.006), (0.019, 0.004), (0.012, 0.008), (0.012, 0.026), (0.0004, 0.027)], "chrome", 14, tint=STEEL)
        q = root + np.array((s * 0.020, -0.004, -0.004))
        p.tube([q + (q - tip) * 0.12, q, tip], 0.0055, "chrome", 9, STEEL)
        with aimed(p, tuple(tip), tuple(tip - q)):
            turned(p, [(0.0055, -0.022), (0.0105, -0.020), (0.0115, 0.0), (0.0070, 0.006), (0.0004, 0.007)], "rubber", 12)


def pedal(p: Mesh) -> None:
    """Before the bass drum's near skin: a board under a chain, a felt ball on its rod, just come back."""
    with at(p, (0.0, 0.222, 0)):
        p.box((-0.05, -0.03, 0.0), (0.05, 0.29, 0.006), "metal", IRON, skip="b")
        for s in (-1, 1):
            p.tube([(s * 0.052, 0.0, 0.004), (s * 0.052, 0.0, 0.175), (s * 0.046, 0.0, 0.184)], 0.0062, "chrome", 9, STEEL)
        p.tube([(-0.054, 0.0, 0.176), (0.054, 0.0, 0.176)], 0.0055, "chrome", 10, STEEL)
        with at(p, (0, 0.275, 0.012), pitch=-22):  # the board, its heel at the far end
            q = np.array([(-0.036, 0.0), (-0.042, -0.10), (-0.046, -0.20), (-0.040, -0.252), (0.0, -0.268), (0.040, -0.252), (0.046, -0.20), (0.042, -0.10), (0.036, 0.0)])
            loops(p, [raise_(q[::1], 0.0), raise_(q[::1], 0.005)], "chrome", dim(STEEL, 0.75), smooth=False, cap=True, first=True)
            for k in range(4):
                p.box((-0.032, -0.055 - 0.034 * k, 0.005), (0.032, -0.047 - 0.034 * k, 0.0066), "rubber", PLAIN, skip="b")
        p.tube([(0, 0.022, 0.115), (0, 0.012, 0.170)], 0.0045, "chrome", 6, dim(STEEL, 0.8))
        head = np.array((0.0, 0.055, 0.330))
        p.tube([(0, 0.0, 0.176), head], 0.0032, "chrome", 8, STEEL)
        with aimed(p, tuple(head), (0, -1, 0.3)):
            turned(p, rounded([(0.0004, -0.026), (0.014, -0.025), (0.025, -0.014), (0.027, 0.0), (0.024, 0.015), (0.012, 0.023), (0.0004, 0.024)], 1), "wool", 14, tint=srgb("#d2c8b0", "wool"))


RIDE = (-0.50, -0.10, 1.035)
"""In the kit's own axes: where the ride cymbal's cup sits on its felt."""
RIDE_TILT = -9.0
_c, _s = math.cos(math.radians(KIT_TURN)), math.sin(math.radians(KIT_TURN))
CYMBAL = (KIT[0] + _c * RIDE[0] - _s * RIDE[1], KIT[1] + _s * RIDE[0] + _c * RIDE[1], KIT[2] + RIDE[2] + DROP)
"""Its place in the plan, height over the HOUSE's floor, for its sound."""
STICK = (-8.28, 2.62, 0.0075 + DROP)
"""Where the second stick has rolled to and come to rest."""
STICK_TURN = 24.0


def drums(a: Asset) -> None:
    """From when he was in a band. Lent for tonight, as every year; his ribbon on it."""
    p = a.near
    with at(p, KIT, KIT_TURN):
        bass(p)
        a.solid_circle((0, 0), 0.27, 0.62)
        pedal(p)
        with at(p, (0.06, 0.075, 0.70), 6, pitch=-22):  # one tom, on a post from the bass drum
            drum(p, 0.152, 0.200, 6, worn=0.45)
            p.bevel_box((-0.022, -0.166, 0.075), (0.022, -0.150, 0.125), 0.003, "chrome", STEEL)
        post = [(0.075, -0.112, 0.560), (0.075, -0.112, 0.800)]
        p.tube(post, 0.0095, "chrome", 12, STEEL)
        with at(p, (0.075, -0.112, 0.566)):
            turned(p, [(0.030, 0.0), (0.030, 0.012), (0.017, 0.018), (0.017, 0.040), (0.0095, 0.043)], "chrome", 18, tint=STEEL)
        wing(p, (0.094, -0.112, 0.592), (1, 0, 0))
        turned(p, [(0.0095, 0.796), (0.016, 0.800), (0.016, 0.824), (0.0004, 0.828)], "chrome", 14, (0.075, -0.112, 0), STEEL)
        # The snare, on a box somebody brought supper in
        with at(p, (0.27, 0.53, 0), 14):
            box_of_pizza(p)
            with at(p, (0, 0, 0.0445)):
                stand(p, 0.175, 0.24, 0.445, 30)
                for k in range(3):  # the basket: three arms and their rubber claws
                    g = math.radians(90 + 120 * k)
                    c, s = math.cos(g), math.sin(g)
                    p.tube([(0.008 * c, 0.008 * s, 0.440), (0.120 * c, 0.120 * s, 0.452), (0.186 * c, 0.186 * s, 0.462), (0.197 * c, 0.197 * s, 0.474), (0.197 * c, 0.197 * s, 0.497)], 0.0046, "chrome", 8, STEEL)
                    p.tube([(0.170 * c, 0.170 * s, 0.4595), (0.190 * c, 0.190 * s, 0.4655), (0.1975 * c, 0.1975 * s, 0.476), (0.1975 * c, 0.1975 * s, 0.500)], 0.0068, "rubber", 8)
                with at(p, (0, 0, 0.481), 20):
                    drum(p, 0.176, 0.132, 8, worn=1.0, tint=STEEL, mat="chrome", one=True)
                    p.bevel_box((-0.016, -0.196, 0.030), (0.016, -0.176, 0.100), 0.003, "chrome", STEEL)
                    p.tube([(0.0, -0.198, 0.040), (0.0, -0.206, 0.085), (0.010, -0.208, 0.096)], 0.003, "chrome", 7, STEEL)
                    with at(p, (0.03, -0.010, 0.132 + 0.0128 + 0.0071), 118):
                        stick(p)
            a.solid_circle((0, 0), 0.18, 0.67)
        # Floor tom on three legs of its own
        with at(p, (-0.455, 0.43, 0), 12):
            with at(p, (0, 0, 0.215)):
                drum(p, 0.203, 0.395, 8, sides=42, worn=0.35)
            for k in range(3):
                g = math.radians(20 + 120 * k)
                c, s = math.cos(g), math.sin(g)
                p.tube(bend([(0.222 * c, 0.222 * s, 0.50), (0.222 * c, 0.222 * s, 0.16), (0.235 * c, 0.235 * s, 0.075), (0.262 * c, 0.262 * s, 0.018)], 2), 0.0048, "chrome", 8, STEEL)
                turned(p, [(0.0120, 0.0), (0.0128, 0.006), (0.0095, 0.024), (0.0050, 0.026)], "rubber", 12, (0.264 * c, 0.264 * s, 0))
                with at(p, yaw=math.degrees(g)):
                    p.bevel_box((0.202, -0.013, 0.350), (0.231, 0.013, 0.395), 0.003, "chrome", STEEL)
                wing(p, (0.230 * c, 0.230 * s, 0.372), (c, s, 0))
            a.solid_circle((0, 0), 0.2, 0.62)
        # Hi-hat
        with at(p, (0.62, 0.37, 0)):
            stand(p, 0.235, 0.27, 0.775, 90, thin=0.0082)
            p.tube([(0, 0, 0.77), (0, 0, 0.985)], 0.0030, "chrome", 8, STEEL)
            turned(p, [(0.0085, 0.772), (0.019, 0.775), (0.019, 0.779), (0.0004, 0.780)], "chrome", 14, tint=STEEL)
            turned(p, [(0.0165, 0.7795), (0.0175, 0.784), (0.0165, 0.790), (0.004, 0.790)], "wool", 14, tint=srgb("#5a5650", "wool"))
            with at(p, (0, 0, 0.7905), 40, pitch=180):  # the lower one lies on its back
                with at(p, (0, 0, 0.0)):
                    cymbal(p, 0.177, 40, 0.045, 0.012, 0.016, 2, 0, under=False)
            with at(p, (0, 0, 0.858), 10, 1.4, 0.8):
                cymbal(p, 0.178, 40, 0.045, 0.012, 0.016, 3, 3, under=False)
            turned(p, [(0.012, 0.856), (0.0125, 0.866), (0.007, 0.867), (0.007, 0.898), (0.0095, 0.900), (0.0095, 0.914), (0.003, 0.916)], "chrome", 12, tint=STEEL)
            wing(p, (0.009, 0, 0.907), (1, 0.4, 0))
            with at(p, (-0.02, 0.05, 0), 8):  # its pedal
                p.box((-0.036, -0.02, 0.0), (0.036, 0.215, 0.005), "metal", IRON, skip="b")
                with at(p, (0, 0.205, 0.010), pitch=-11):
                    p.bevel_box((-0.034, -0.215, 0.0), (0.034, 0.0, 0.006), 0.002, "chrome", dim(STEEL, 0.75))
                    for k in range(5):
                        p.box((-0.026, -0.05 - 0.034 * k, 0.006), (0.026, -0.042 - 0.034 * k, 0.0075), "rubber", PLAIN, skip="b")
            tied(p, 0.0092, 0.655, "den", 3, 0.013, 0.036)
        # The ride's stand; the cymbal is a thing of its own
        with at(p, (RIDE[0], RIDE[1], 0)):
            stand(p, 0.26, 0.30, RIDE[2] - 0.045, 60, thin=0.0082)
            turned(p, [(0.0082, RIDE[2] - 0.055), (0.0125, RIDE[2] - 0.052), (0.0125, RIDE[2] - 0.036), (0.006, RIDE[2] - 0.033)], "chrome", 12, tint=STEEL)
            wing(p, (0.012, 0, RIDE[2] - 0.044), (1, 0, 0))
            with at(p, (0, 0, RIDE[2]), pitch=RIDE_TILT):
                p.tube([(0, 0, -0.036), (0, 0, 0.034)], 0.0036, "chrome", 8, STEEL)
                turned(p, [(0.0135, -0.0125), (0.0145, -0.008), (0.0135, -0.0016), (0.004, -0.0014)], "wool", 14, tint=srgb("#5a5650", "wool"))
                turned(p, [(0.0135, 0.0004), (0.0145, 0.005), (0.0130, 0.0105), (0.004, 0.0108)], "wool", 14, tint=srgb("#5a5650", "wool"))
                wing(p, (0, 0, 0.011), (0, 0, 1))
                with at(p, roll=5):  # as far as it swings
                    cymbal(p, 0.255, 48, 0.058, 0.020, 0.021, 5, 5)
        # The stool he got up from
        with at(p, (0.05, 0.92, 0)):
            stand(p, 0.215, 0.25, 0.42, 90, 0.0135)
            pad_ = [(0.020, 0.419), (0.158, 0.422), (0.172, 0.442), (0.173, 0.472), (0.166, 0.491), (0.145, 0.500), (0.065, 0.492), (0.0004, 0.487)]
            turned(p, pad_, "car", 36, tint=srgb("#1e1c1e", "car"))
            t = np.linspace(0, 2 * math.pi, 37)
            p.tube(np.c_[0.1695 * np.cos(t), 0.1695 * np.sin(t), np.full(37, 0.4865)], 0.0030, "cloth_plain", 3, srgb("#c8c0ac", "cloth_plain"), caps=False)
            a.solid_circle((0, 0), 0.17, 0.5)
        with at(p, (-0.20, 0.86, 0), 200):
            glass(p, "tall", "den", 0.3, "beer", 14, seed=4)
    with at(p, (STICK[0], STICK[1], STICK[2] - DROP), STICK_TURN):
        stick(p)


def box_of_pizza(p: Mesh) -> None:
    """Empty, shut, a ring of grease come through its lid; under the snare it stops the ringing."""
    w, h, card = 0.205, 0.043, ink("#cbb68e")
    soft(p, (-w, -w, 0), (w, w, h), 0.003, "paper", card, "b")
    p.box((-w - 0.0006, -w - 0.0006, h - 0.014), (w + 0.0006, w + 0.0006, h - 0.0128), "paper", dim(card, 0.45), skip="bt")
    p.poly([(x, y, h + 0.0005) for x, y in blob(0.05, -0.08, 0.055, 4, 16)], "paper", dim(card, 0.78))
    red = ink("#a8281e")
    t = np.arange(28) / 28 * 2 * math.pi
    p.add(np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(28, h + 0.0009)] for r in (0.150, 0.158)]), [(i, 28 + i, 28 + (i + 1) % 28, (i + 1) % 28) for i in range(28)], "paper", red)
    quad(p, -0.10, 0.010, 0.10, 0.018, "paper", red, -w - 0.0010)


# --- What sings and hums
def microphone(p: Mesh) -> None:
    """From the church hall: a cast foot, a pipe in a pipe, the head turned to whoever stands on the worn place. Its cable goes once round the pipe and over the floor to the amplifier."""
    x, y = MIC
    with at(p, (x, y, THICK + 0.001)):
        grey = srgb("#3c3f40", "enamel")
        turned(p, [(0.126, 0.0), (0.129, 0.006), (0.124, 0.014), (0.070, 0.024), (0.022, 0.034), (0.0165, 0.062), (0.0115, 0.064)], "enamel", 34, tint=grey)
        p.tube([(0, 0, 0.06), (0, 0, 0.90)], 0.0112, "chrome", 14, STEEL, caps=False)
        turned(p, [(0.0112, 0.850), (0.0175, 0.856), (0.0175, 0.914), (0.0078, 0.923)], "chrome", 16, tint=dim(STEEL, 0.9))
        p.tube([(0, 0, 0.92), (0, 0, 1.385)], 0.0076, "chrome", 12, STEEL, caps=False)
        head, tail = np.array((0.004, -0.085, 1.462)), np.array((-0.004, 0.085, 1.372))
        way = head - tail
        turned(p, [(0.0078, 1.376), (0.0125, 1.380), (0.0125, 1.398), (0.0004, 1.402)], "plastic", 12, tint=BLACK)
        with aimed(p, tuple(tail), tuple(way)):
            turned(p, [(0.0225, 0.062), (0.0225, 0.102), (0.0200, 0.103)], "plastic", 14, tint=BLACK)  # the clip that holds it
            turned(p, [(0.0095, -0.030), (0.0095, 0.0), (0.0112, 0.001), (0.0135, 0.020), (0.0190, 0.128), (0.0205, 0.134)], "metal", 18, tint=srgb("#55575a", "metal"))
            turned(p, [(0.0205, 0.134), (0.0255, 0.143), (0.0245, 0.152)], "chrome", 18, tint=STEEL)
            turned(p, [(0.0245, 0.152), (0.0262, 0.160), (0.0252, 0.174), (0.0195, 0.187), (0.0100, 0.1945), (0.0004, 0.1965)], "metal", 18, tint=srgb("#8f9294", "metal"))
            out = p.world((0, 0, -0.030))
    turn = [(x + 0.022 * math.cos(t), y + 0.022 * math.sin(t), z) for t, z in zip(np.linspace(1.6, 8.2, 7), np.linspace(1.20, 0.66, 7), strict=True)]
    path = [out, (x - 0.004, y + 0.135, 1.33), (x + 0.002, y + 0.085, 1.24), *turn, (x + 0.03, y + 0.05, 0.40), (x + 0.05, y + 0.14, 0.05), (x + 0.03, y + 0.26, 0.0), (x + 0.16, y + 0.42, 0.0), (x + 0.44, y + 0.36, 0.0), (x + 0.46, y + 0.17, 0.0), (x + 0.27, y + 0.20, 0.006), (x + 0.30, y + 0.40, 0.006), (x + 0.66, y + 0.36, 0.0), (x + 1.10, y + 0.30, 0.0), (x + 1.31, y + 0.17, 0.0), (JACK[0] + 0.012, JACK[1] + 0.050, 0.12), (JACK[0] + 0.004, JACK[1] + 0.030, 0.38), JACK]
    wire(p, path, "#1b1b1e", 0.0034, 4, 3)


MIC = (-8.12, 2.10)
AMP = (-6.99, 1.93, 178.0)
JACK = (AMP[0] + 0.228, AMP[1] + 0.150, 0.468)


def amplifier(a: Asset) -> None:
    """Thirty watts in lacquered tweed, his too. It is on: the red eye burns. On it a glass of the quiet man's, who has just given the guitar its A, and the fork he had it from."""
    p = a.near
    w, d, h, foot = 0.30, 0.125, 0.530, 0.018
    tweed, ox, gold = srgb("#a9824a", "cloth_plain"), srgb("#3c1d18", "wool"), srgb("#b4924e", "cloth_plain")
    with at(p, (AMP[0], AMP[1], 0), AMP[2]):
        a.solid_box(-w, -d, w, d, h)
        for x in (-w + 0.05, w - 0.05):
            for y in (-d + 0.04, d - 0.04):
                turned(p, [(0.016, 0.0), (0.018, foot)], "rubber", 10, (x, y, 0))
        first = len(p.faces)
        soft(p, (-w, -d, foot), (w, d, h), 0.007, "cloth_plain", tweed, "fk")
        e, z0, z1, deep = 0.021, foot + 0.021, h - 0.021, 0.020
        rim = lambda q, y: [(-w + q, y, foot + q), (w - q, y, foot + q), (w - q, y, h - q), (-w + q, y, h - q)]
        for y, turn in ((-d, 1), (d, -1)):
            v = np.array([*rim(0, y), *rim(e, y), *rim(e, y + deep * turn)])
            p.add(v, [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i)[::turn] for k in (0, 1) for i in range(4)], "cloth_plain", tweed)
        for i in range(first, len(p.faces)):
            p.uvs[i] = p.uvs[i] * 3.0
        y, split = -d + deep, h - 0.098
        quad(p, -w + e, z0, w - e, split, "wool", ox, y)
        for k in range(15):  # gold threads woven through the grille
            x = -w + e + (2 * w - 2 * e) * (k + 0.5) / 15
            quad(p, x - 0.0011, z0, x + 0.0011, split, "cloth_plain", gold, y - 0.0006)
        edge = [(-w + e + 0.003, y - 0.002, z0 + 0.003), (w - e - 0.003, y - 0.002, z0 + 0.003), (w - e - 0.003, y - 0.002, split - 0.003), (-w + e + 0.003, y - 0.002, split - 0.003)]
        for q, r in zip(edge, edge[1:] + edge[:1], strict=True):
            p.tube([q, r], 0.0034, "cloth_plain", 5, gold, caps=False)
        quad(p, -w + e, split, w - e, z1, "enamel", srgb("#2c1d17", "enamel"), y)
        cream, mid = srgb("#d9cda8", "plastic"), (split + z1) / 2
        for k in range(6):
            x = -0.150 + 0.062 * k
            t = math.radians((-40, 60, 20, 95, -80, 10)[k])
            for g in np.linspace(-2.3, 2.3, 7):
                u = np.array((math.sin(g), math.cos(g)))
                n = np.array((u[1], -u[0])) * 0.0006
                p.poly([(x + c[0], y - 0.0004, mid + c[1]) for c in (u * 0.0175 + n, u * 0.0215 + n, u * 0.0215 - n, u * 0.0175 - n)][::-1], "plastic", cream)
            with at(p, (x, y, mid), pitch=90):
                turned(p, [(0.0145, 0.0), (0.0130, 0.0045), (0.0004, 0.0055)], "plastic", 14, tint=cream)
                with at(p, yaw=-math.degrees(t)):
                    p.box((-0.0036, -0.0105, 0.004), (0.0036, 0.0170, 0.0160), "plastic", cream, skip="b")
        eye = (0.228, y, mid)
        with at(p, eye, pitch=90):
            turned(p, [(0.0125, 0.0), (0.0120, 0.004), (0.0092, 0.0050)], "chrome", 16, tint=STEEL)
            turned(p, [(0.0092, 0.0040), (0.0078, 0.0100), (0.0004, 0.0132)], "lit", 12, tint=glow("#ff2410", 1.4))
        a.lamp("figure", (eye[0], eye[1] - 0.030, eye[2]), 0.005, (1, 0.05, 0.015), 0.012, "garage")
        for x in (-0.250, -0.228):
            with at(p, (x, y, mid - 0.012 + (0.024 if x < -0.24 else 0)), pitch=90):
                turned(p, [(0.0068, 0.0), (0.0062, 0.0030), (0.0032, 0.0032)], "chrome", 10, tint=STEEL)
                p.poly([(0.0032 * math.cos(g), 0.0032 * math.sin(g), 0.0031) for g in np.arange(8) * math.pi / 4], "plastic", (0.01, 0.01, 0.01, 0))
        with at(p, (-0.228, y, mid - 0.012), pitch=90):  # the microphone's plug
            turned(p, [(0.0032, 0.003), (0.0032, 0.006), (0.0074, 0.0065), (0.0074, 0.030), (0.0040, 0.036)], "chrome", 12, tint=STEEL)
        # A strap of leather to carry it by
        way = bend([(-0.110, 0, h + 0.002), (-0.095, 0, h + 0.014), (-0.05, 0, h + 0.026), (0.0, 0, h + 0.029), (0.05, 0, h + 0.026), (0.095, 0, h + 0.014), (0.110, 0, h + 0.002)], 2)
        n = len(way)
        rows = [way + (0, s * 0.0125, 0.0028 * t) for s, t in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        p.add(np.vstack(rows), [(k * n + i, k * n + i + 1, (k + 1) % 4 * n + i + 1, (k + 1) % 4 * n + i)[::-1] for k in range(4) for i in range(n - 1)], "car", srgb("#4a2c1c", "car"), smooth=False)
        for s in (-1, 1):
            p.box((s * 0.110 - 0.014, -0.0155, h), (s * 0.110 + 0.014, 0.0155, h + 0.0065), "chrome", STEEL, skip="b")
        # From behind: two boards, and between them the loudspeaker's back
        y = d - deep
        quad_ = lambda lo, hi, z, t, mat="cloth_plain": p.poly([(w - e, z, lo), (-w + e, z, lo), (-w + e, z, hi), (w - e, z, hi)], mat, t)
        quad_(z0, z1, -0.02, (0.03, 0.026, 0.022, 0), "oak")
        quad_(z0, 0.150, y, dim(tweed, 0.8))
        quad_(0.385, z1, y, dim(tweed, 0.8))
        with at(p, (0.0, -0.018, 0.268), pitch=-90):
            turned(p, [(0.112, 0.0), (0.060, 0.050), (0.052, 0.054), (0.052, 0.084), (0.0004, 0.086)], "metal", 20, tint=IRON)
        with at(p, (0.12, y, 0.10), pitch=-90):
            turned(p, [(0.009, 0.0), (0.0085, 0.008), (0.005, 0.010)], "rubber", 10)
        cord = p.world((0.12, y + 0.010, 0.10))
        z = h + 0.0004
        with at(p, (0.195, -0.030, z), 25):
            glass(p, "rocks", "blue", 0.42, "whisky", ice=1, seed=6)
        with at(p, (-0.180, -0.072, z + 0.0042), 9):  # the fork, flat on its side
            t = np.linspace(-math.pi / 2, math.pi / 2, 8)
            u = [(0.0, 0.0115, 0), *[(-0.0115 - 0.0115 * math.cos(g), -0.0115 * math.sin(g), 0) for g in t[1:-1]], (0.0, -0.0115, 0)]
            steel = srgb("#8f98a4", "chrome")
            p.tube([(0.115, 0.0115, 0), *u, (0.115, -0.0115, 0)], 0.0036, "chrome", 6, steel)
            p.tube([(-0.023, 0, 0), (-0.062, 0, 0)], 0.0034, "chrome", 8, steel, caps=False)
            ball(p, (-0.064, 0, 0.0008), 0.0050, "chrome", steel, 9, 5)
        a.sound("hum", (0, 0, 0.27))
    outlet(p, "E", G, 1.42, 0.58)
    with on(p, "E", G, 1.42, 0.58):
        q = plug(p, hue="#241a16")
        with at(p, (-0.028, -0.030, -0.105), roll=78):
            label(p, "LEAVE ON", 0.0115, back=True)
    wire(p, [q, (G - 0.026, 1.43, 0.40), (G - 0.05, 1.47, 0.06), (G - 0.12, 1.60, 0.0), (G - 0.34, 1.70, 0.0), (AMP[0] - 0.10, 2.085 - 0.21, 0.02), cord], "#241a16", 0.0036, 4, 3)


def guitar(p: Mesh) -> None:
    """Steel strings, spruce gone the colour of tea; in tune since ten minutes ago. In a stand of bent pipe, its woven strap hanging down one side."""
    with at(p, (-7.60, 1.90, THICK + 0.001), 172):
        black = srgb("#1c1c1e", "enamel")
        # The stand: two yokes on a frame, three feet
        for s in (-1, 1):
            p.tube(bend([(s * 0.045, 0.085, 0.50), (s * 0.06, 0.080, 0.22), (s * 0.075, 0.055, 0.115), (s * 0.155, -0.165, 0.010)], 3), 0.0068, "enamel", 8, black)
            p.tube(bend([(s * 0.072, 0.060, 0.125), (s * 0.090, 0.0, 0.112), (s * 0.090, -0.092, 0.105), (s * 0.090, -0.100, 0.140)], 3), 0.0066, "rubber", 8)
            turned(p, [(0.0095, -0.009), (0.0095, 0.010), (0.0004, 0.012)], "rubber", 9, (s * 0.155, -0.165, 0.010))
        p.tube([(-0.076, 0.058, 0.120), (0.076, 0.058, 0.120)], 0.0060, "enamel", 8, black)
        p.tube([(0, 0.060, 0.118), (0, 0.205, 0.010)], 0.0068, "enamel", 8, black)
        turned(p, [(0.0095, -0.009), (0.0095, 0.010), (0.0004, 0.012)], "rubber", 9, (0, 0.205, 0.010))
        p.tube([(-0.045, 0.085, 0.50), (0.045, 0.085, 0.50)], 0.0066, "rubber", 8)
        with at(p, (0, -0.0715, 0.1165), pitch=-13):  # the guitar itself: its front at y 0, its lower edge at z 0
            half = bend([(0.0, 0.0), (0.085, 0.004), (0.150, 0.034), (0.186, 0.088), (0.196, 0.145), (0.183, 0.205), (0.148, 0.255), (0.126, 0.295), (0.126, 0.338), (0.139, 0.382), (0.142, 0.418), (0.128, 0.455), (0.092, 0.483), (0.040, 0.494), (0.0, 0.495)], 2)
            o = np.vstack([half, half[-2:0:-1] * (-1, 1)])
            n, deep, hole = len(o), 0.098, np.array((0.0, 0.335))
            at_y = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]
            a_ = np.arctan2(o[:, 1] - hole[1], o[:, 0])
            c = hole + 0.050 * np.c_[np.cos(a_), np.sin(a_)]
            c2 = hole + 0.062 * np.c_[np.cos(a_), np.sin(a_)]
            inner = o - (o - hole) / np.linalg.norm(o - hole, axis=1, keepdims=True) * 0.0045
            spruce, side, ivory, dark = srgb("#c08a48", "oak"), srgb("#5a2c1a", "walnut"), srgb("#d8caa0", "plastic"), srgb("#1f1614", "plastic")
            band_ = lambda u, v, yu, yv, mat, t: p.add(np.vstack([at_y(u, yu), at_y(v, yv)]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat, t, smooth=yu != yv)
            band_(o, inner, 0, 0, "plastic", ivory)
            band_(inner, c2, 0, 0, "oak", spruce)
            band_(c2, c, 0, 0, "plastic", dark)
            band_(c, c, 0, 0.004, "oak", dim(spruce, 0.6))
            p.poly(at_y(c, 0.030), "walnut", (0.05, 0.035, 0.03, 0))
            band_(o, o, 0.004, 0, "plastic", ivory)
            band_(o, o, deep, 0.004, "walnut", side)
            p.poly(at_y(o, deep)[::-1], "walnut", dim(side, 1.1))
            t = np.linspace(-0.62, -2.05, 9)  # where a pick would scratch it: along the hole, then a drop's round end
            guard = [*(hole + 0.0655 * np.c_[np.cos(t), np.sin(t)])[::-1], (0.074, 0.298), (0.092, 0.268), (0.096, 0.236), (0.082, 0.212), (0.056, 0.203), (0.026, 0.216), (0.004, 0.240)]
            m = len(guard)
            p.add(np.array([*((q[0], -0.0008, q[1]) for q in guard), (0.055, -0.0008, 0.248)]), [(i, (i + 1) % m, m) for i in range(m)], "plastic", srgb("#3a1a10", "plastic"))
            p.bevel_box((-0.078, -0.0095, 0.150), (0.078, 0.0, 0.178), 0.003, "walnut", (0.20, 0.15, 0.13, 0))
            p.box((-0.036, -0.0125, 0.1700), (0.036, -0.009, 0.1728), "plastic", ivory, skip="k")
            for k in range(6):
                p.box((-0.0290 + 0.0116 * k - 0.0022, -0.0118, 0.1572), (-0.0290 + 0.0116 * k + 0.0022, -0.0094, 0.1616), "plastic", ivory, skip="k")
            # Neck, frets, head
            z0, z1, w0, w1 = 0.400, 0.862, 0.0275, 0.0215
            wide = lambda z: w0 + (w1 - w0) * (z - z0) / (z1 - z0)
            ebony = srgb("#2a1a14", "walnut")
            f = [(-w0, z0), (w0, z0), (w1, z1), (-w1, z1)]
            loops(p, [np.array([(x, y, z) for x, z in f]) for y in (0.0, -0.0062)], "walnut", ebony, smooth=False, cap=True)
            g = np.linspace(0, math.pi, 7)
            for q0, q1 in ((0.488, z1 + 0.004),):
                rows = [np.c_[wide(z) * np.cos(g), 0.0002 + 0.0205 * np.sin(g), np.full(7, z)] for z in (q0, q1)]
                p.add(np.vstack(rows), [(i + 1, i, 7 + i, 8 + i)[::-1] for i in range(6)], "walnut", side, smooth=True)
            scale = z1 - 0.1715
            for k in range(1, 15):
                z = z1 - scale * (1 - 2 ** (-k / 12))
                if z > z0 + 0.004:
                    p.box((-wide(z), -0.0074, z - 0.0009), (wide(z), -0.0062, z + 0.0009), "chrome", STEEL, skip="kbt")
                if k in (3, 5, 7, 9, 12):
                    zz = z + scale * 2 ** (-k / 12) * 0.029
                    p.poly([(0.0032 * math.cos(q), -0.0066, zz + 0.0032 * math.sin(q)) for q in np.arange(8) * math.pi / 4], "plastic", ivory)
            p.box((-w1, -0.0098, z1), (w1, 0.0, z1 + 0.0045), "plastic", ivory, skip="k")
            with at(p, (0, 0.0, z1 + 0.0045), pitch=-13):
                f = [(-w1, 0.0), (w1, 0.0), (0.033, 0.040), (0.0375, 0.178), (0.018, 0.190), (0.0, 0.184), (-0.018, 0.190), (-0.0375, 0.178), (-0.033, 0.040)]
                loops(p, [np.array([(x, y, z) for x, z in f]) for y in (0.0145, 0.0)], "walnut", ebony, smooth=False, cap=True, first=True)
                pegs = [(s * 0.0215, 0.052 + 0.045 * k) for s in (-1, 1) for k in range(3)]
                for x, z in pegs:
                    p.tube([(x, 0.0, z), (x, -0.011, z)], 0.0032, "chrome", 7, STEEL)
                    s = 1 if x > 0 else -1
                    p.tube([(s * 0.034, 0.0075, z), (s * 0.047, 0.0075, z)], 0.0024, "chrome", 5, STEEL, caps=False)
                    p.tube([(s * 0.044, 0.0075, z), (s * 0.050, 0.0075, z), (s * 0.062, 0.0075, z)], [0.0030, 0.0080, 0.0055], "chrome", 7, dim(STEEL, 1.1))
                ends = [np.linalg.inv(p.frames[-2]) @ p.frames[-1] @ (x, -0.007, z, 1) for x, z in pegs]
            order = [ends[0], ends[1], ends[2], ends[5], ends[4], ends[3]]
            for k, q in enumerate(order):
                x0, x1 = -0.0290 + 0.0116 * k, -0.0172 + 0.00688 * k
                r = (0.0009, 0.0008, 0.0007, 0.00055, 0.00045, 0.0004)[k] * 1.25
                p.tube([(x0, -0.0128, 0.1714), (x1, -0.0102, z1 + 0.002), tuple(q[:3])], r, "chrome", 3, BRASS if k < 4 else STEEL, caps=False)
            # The strap: tied under the head, down behind the shoulder, back to the pin
            red, sand = srgb("#7a2420", "cloth_plain"), srgb("#c0a468", "cloth_plain")
            line = bend([(0.004, 0.022, 0.905), (-0.052, 0.030, 0.730), (-0.147, 0.050, 0.430), (-0.188, 0.052, 0.270), (-0.207, 0.052, 0.140), (-0.180, 0.055, 0.010), (-0.095, 0.056, -0.058), (-0.030, 0.052, -0.030), (0.0, 0.050, -0.004)], 2)
            d_ = np.gradient(line, axis=0)
            across = np.cross(d_ / np.linalg.norm(d_, axis=1, keepdims=True), (0.35, 0.94, 0.0))
            across = np.cross(np.cross(across, d_), (0, 0, 0)) + np.array((0.0, 1.0, 0.0)) * 0.0232
            band(p, line, across, red, sand)
            turned(p, [(0.0065, 0), (0.0040, 0.004), (0.0070, 0.009), (0.0004, 0.011)][::-1], "chrome", 9, (0, 0.050, -0.0105), STEEL)


def hideout(a: Asset) -> None:
    """Behind the amplifier, where nobody looks: the son of the silver ribbon has been here longest. His coat to sit on, his board, his glass, a book face down at the page."""
    p = a.near
    with at(p, (-6.87, 0.71, 0), 84):
        navy = srgb("#2b3a52", "cloth_plain")
        folded(p, 0.46, 0.36, 0.085, navy, "cloth_plain", 5)
        soft(p, (-0.17, 0.105, 0.0855), (0.17, 0.172, 0.108), 0.008, "wool", srgb("#8a7a60", "wool"), "b", once=True)  # its collar
        p.box((-0.0035, -0.178, 0.0868), (0.0035, 0.104, 0.0888), "chrome", STEEL, skip="b")
    with at(p, (-7.165, 1.27, 0), 95):  # the board on its wheels
        L_, half, z = 0.395, 0.100, 0.098
        nu, nv = 14, 2
        t = np.array([-1, -0.96, -0.88, -0.74, -0.62, -0.5, -0.25, 0, 0.25, 0.5, 0.62, 0.74, 0.88, 0.96, 1.0])
        wide = half * np.sqrt(np.clip(1 - np.clip((np.abs(t) - 0.72) / 0.28, 0, 1) ** 2 * 0.985, 0, 1))
        kick = z + 0.052 * np.clip((np.abs(t) - 0.62) / 0.38, 0, 1) ** 1.3
        g = np.array([[(x * L_, w * s, k + 0.004 * abs(s)) for x, w, k in zip(t, wide, kick, strict=True)] for s in (-1, 0, 1)])
        m = nu + 1
        f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(nv) for i in range(nu)]
        p.add(g.reshape(-1, 3), f, "rubber", (0.55, 0.55, 0.56, 0), smooth=True)
        p.add(g.reshape(-1, 3) - (0, 0, 0.011), [q[::-1] for q in f], "car", srgb("#c8501e", "car"), smooth=True)
        o = np.vstack([g[0], g[2][::-1]])
        k = len(o)
        p.add(np.vstack([o - (0, 0, 0.011), o]), [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)], "oak", (0.7, 0.8, 0.9, 0), smooth=True)
        for s in (-1, 1):
            p.box((s * 0.215 - 0.028, -0.026, 0.066), (s * 0.215 + 0.028, 0.026, 0.0875), "metal", STEEL, skip="t")
            p.tube([(s * 0.215, -0.095, 0.0265), (s * 0.215, 0.095, 0.0265)], 0.0050, "chrome", 7, STEEL)
            p.bevel_box((s * 0.215 - 0.012, -0.055, 0.020), (s * 0.215 + 0.012, 0.055, 0.050), 0.005, "metal", STEEL)
            p.box((s * 0.215 - 0.009, -0.015, 0.045), (s * 0.215 + 0.009, 0.015, 0.068), "metal", STEEL, skip="bt")
            for e in (-1, 1):
                with at(p, (s * 0.215, e * 0.078, 0.0265), pitch=-90 * e):
                    turned(p, [(0.008, -0.017), (0.0225, -0.017), (0.0262, -0.010), (0.0262, 0.010), (0.0225, 0.017), (0.0004, 0.014)], "plastic", 13, tint=srgb("#d8d0a8", "plastic"))
    with at(p, (-7.20, 0.60, 0), -40):
        glass(p, "tall", "icicles", 0.45, "cola", 14, seed=11)
    with at(p, (-6.85, 1.14, 0.0), 68):  # a paperback, open, on its face
        for s in (-1, 1):
            with at(p, (0, 0, 0.026), roll=s * 17), at(p, pitch=-90):
                with at(p, (s * 0.053, 0, 0)):
                    if s > 0:
                        hang(p, "wares", "cover_space", 0.105, 0.172, -0.0012)
                    else:
                        quad(p, -0.0525, -0.086, 0.0525, 0.086, "paper", ink("#1c1836"), -0.0012)
                    p.box((-0.0515, -0.0010, -0.0845), (0.0510, 0.0050, 0.0845), "paper", ink("#cfc4a4"), skip="f")


# --- Along the gable
def shovel(p: Mesh, wide: float, tall: float, long: float, dye: Tint, mat: str, shaft: Tint, bulge: float = 0.05, point: float = 0.0, k: float = 1.0) -> None:
    """Hanging by its D from the nail at the origin, its blade down, its hollow to the room."""
    with at(p, scale=k):
        r, low = 0.0142, -(long - tall)
        first = len(p.faces)
        p.tube([(0, -0.030, -0.118), (0, -0.030, low * 0.55), (0, -0.030, low - 0.05)], r, "oak", 12, shaft)
        grained(p, first)
        grip = srgb("#1d1d20", "plastic") if point == 0 else IRON
        for s in (-1, 1):
            p.tube(bend([(0.0, -0.030, -0.135), (s * 0.014, -0.030, -0.100), (s * 0.052, -0.030, -0.062), (s * 0.056, -0.030, -0.012)], 1), 0.0092, "plastic" if point == 0 else "metal", 7, grip, caps=False)
        p.tube([(-0.060, -0.030, -0.0115), (0.060, -0.030, -0.0115)], 0.0128, "plastic" if point == 0 else "oak", 12, grip if point == 0 else shaft)
        turned(p, [(r + 0.0005, low - 0.07), (r + 0.0040, low - 0.05), (r + 0.0030, low + 0.045), (r, low + 0.05)], mat, 12, (0, -0.030, 0), dye)
        nu, nv = 8, 3
        u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1))
        half = wide / 2 * (1 - 0.06 * v) * np.where(np.abs(u) > 0.99, 1.0, 1.0)
        z = low - 0.045 - tall * (1 - v) * (1 + point * (1 - u**2) - point)
        z = np.where(v > 0.99, z - 0.018 * np.abs(u) ** 3, z)
        y = -0.030 + 0.012 - bulge * (u**2) * (0.55 + 0.45 * v) - bulge * 0.75 * (1 - v) ** 2
        g = np.stack([half * u, y, z], -1).reshape(-1, 3)
        m = nu + 1
        both_sides(p, g, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(nv) for i in range(nu)], mat, dye, 0.8, 0.003)


def rake(p: Mesh) -> None:
    """For leaves: a fan of spring steel, its tips bent over."""
    wood: Tint = (0.66, 0.70, 0.74, 0)
    with at(p, (0, -0.030, 0)):
        first = len(p.faces)
        p.tube([(0, 0, 0.0), (0, 0, -0.95)], 0.0125, "oak", 11, wood)
        grained(p, first)
        turned(p, [(0.0135, -1.03), (0.0150, -1.02), (0.0150, -0.92), (0.0130, -0.915)], "metal", 11, tint=srgb("#2f5a44", "metal"))
        hub = np.array((0, 0, -1.0))
        green = srgb("#2f5a44", "metal")
        n = 13
        for k in range(n):
            g = (k / (n - 1) - 0.5) * 1.12
            way = np.array((math.sin(g), 0, -math.cos(g)))
            a, b, c = hub + way * 0.02, hub + way * 0.40 + (0, 0.006, 0), hub + way * 0.425 + (0, -0.018, -0.012)
            across = np.array((math.cos(g), 0, math.sin(g))) * 0.0032
            for s, turn in ((-0.0006, 1), (0.0006, -1)):
                v = np.array([q + across * e + (0, s, 0) for q in (a, b, c) for e in (-1, 1)])
                p.add(v, [(0, 2, 3, 1)[::-turn], (2, 4, 5, 3)[::-turn]], "metal", green if turn > 0 else dim(green, 0.8))
        t = np.linspace(-0.46, 0.46, 6)
        p.tube([hub + (0.225 * math.sin(g), -0.0025, -0.225 * math.cos(g)) for g in t], 0.0030, "metal", 5, green)


def tools(p: Mesh) -> None:
    """On nails along a board, as they hang all winter, but for the tinsel."""
    raw: Tint = (0.62, 0.70, 0.80, 0.0)
    x, z = STUD + 0.020, 1.86
    first = len(p.faces)
    p.box((STUD, 0.96, z - 0.065), (x, 2.90, z + 0.035), "oak", dim(PINE, 0.86), skip="l")
    grained(p, first)
    what: tuple[tuple[float, Callable[[], None]], ...] = (
        (1.16, lambda: shovel(p, 0.34, 0.40, 1.22, srgb("#9aa0a4", "metal"), "metal", raw, 0.045)),
        (1.58, lambda: rake(p)),
        (1.98, lambda: shovel(p, 0.20, 0.29, 1.02, srgb("#4e5256", "metal"), "metal", raw, 0.022, 0.30)),
        (2.36, lambda: shovel(p, 0.46, 0.36, 1.28, srgb("#1c2630", "plastic"), "plastic", raw, 0.060)),
        (2.72, lambda: shovel(p, 0.40, 0.36, 1.24, srgb("#b3261e", "plastic"), "plastic", srgb("#b3261e", "oak"), 0.055, k=0.56)),
    )
    for y, draw in what:
        with on(p, "W", x, y, z):
            for s in (-1, 1) if draw is not what[1][1] else (0,):
                p.tube([(s * 0.026, 0.002, 0.0035), (s * 0.026, -0.056, 0.0065)], 0.0021, "metal", 6, IRON)
            if draw is what[1][1]:
                p.tube([(0, -0.004, 0.004), (0.0, -0.030, 0.012), (0.0, -0.030, -0.03)], 0.0016, "cloth_plain", 5, srgb("#c8bc9c", "cloth_plain"), caps=False)
            draw()
    # Tinsel, from nail to nail over all of it, one end let hang
    nails = [(1.00, 1.885), (1.37, 1.900), (1.78, 1.885), (2.17, 1.900), (2.54, 1.885), (2.87, 1.900)]
    line: list[np.ndarray] = [np.array((x + 0.040, 1.00 - 0.012 * math.sin(k * 0.9), 1.885 - 0.62 + 0.0165 * k)) for k in range(38)]
    for (y0, z0), (y1, z1) in pairwise(nails):
        q = hang_line((x + 0.040, y0, z0), (x + 0.040, y1, z1), 0.135, 24)
        line += list(q[1:] if line else q)
    c = np.array(line)
    c[:, 0] += 0.018 * np.sin(np.linspace(0, 6 * math.pi, len(c))) ** 2 + 0.030
    tinsel_rope(p, c, np.tile((1.0, 0.0, 0.0), (len(c), 1)), 0.036, srgb("#c9ccd4", "tinsel"))
    for y, zz in nails:
        with on(p, "W", x, y, zz):
            p.tube([(0, 0.002, -0.003), (0, -0.062, 0.004)], 0.0019, "metal", 6, IRON)


TABLE = 3.98
TOP = 0.735


def carrier(p: Mesh) -> None:
    """pathings.wire_carrier for six, of thinner stuff, where one has to stoop to see it."""
    tin_, r, c, tall = srgb("#9a9c98", "metal"), 0.0024, 0.098, 0.17
    w, d = 1.5 * c, c
    ways = [[(-w, -d, z), (w, -d, z), (w, d, z), (-w, d, z), (-w, -d, z)] for z in (0.006, 0.075, tall)]
    for way in ways:
        for q in pairwise(way):
            p.tube(q, r, "metal", 4, tin_, caps=False)
    for i in range(4):
        x = -w + c * i
        for q in pairwise([(x, -d, tall), (x, -d, 0.006), (x, d, 0.006), (x, d, tall)]):
            p.tube(q, r, "metal", 4, tin_, caps=False)
        p.tube([(x, -d, 0.12), (x, d, 0.12)], r, "metal", 4, tin_, caps=False)
    p.tube([(-w, 0, 0.12), (w, 0, 0.12)], r, "metal", 4, tin_, caps=False)
    p.tube(bend([(-w, 0, 0.12), (-w, 0, tall + 0.09), (-w * 0.6, 0, tall + 0.155), (w * 0.6, 0, tall + 0.155), (w, 0, tall + 0.09), (w, 0, 0.12)], 2), 0.0032, "metal", 6, tin_, caps=False)


def empty(p: Mesh, sides: int = 15) -> None:
    """A quart, washed, with nothing in it since 1983."""
    p.clear([(0.0400, 0.0), (0.0455, 0.006), (0.0455, 0.125), (0.0420, 0.152), (0.0290, 0.184), (0.0218, 0.212), (0.0250, 0.222), (0.0245, 0.238), (0.0195, 0.239), (0.0185, 0.215)], sides)
    turned(p, [(0.0248, 0.2368), (0.0205, 0.2397)], "glaze", sides, tint=RIM)
    turned(p, [(0.0405, 0.0004), (0.0445, 0.0040)], "glaze", sides, tint=dim(RIM, 0.6))


def beer(p: Mesh, dye: str, tall: float, cap: bool = True, sides: int = 12, foot: float = 0.0, label_: str = "") -> None:
    """A bottle with no name on it; foot: from where on up one sees it."""
    t = srgb(dye, "glaze")
    prof = [(0.0300, 0.0), (0.0305, tall * 0.54), (0.0265, tall * 0.62), (0.0160, tall * 0.75), (0.0130, tall * 0.84), (0.0130, tall * 0.955), (0.0142, tall * 0.965), (0.0120, tall)]
    prof = [(float(np.interp(foot, [q[1] for q in prof], [q[0] for q in prof])), foot), *(q for q in prof if q[1] > foot + 0.004)] if foot else prof
    turned(p, prof, "glaze", sides, tint=t)
    if label_:
        turned(p, [(0.0308, tall * 0.14), (0.0312, tall * 0.44)], "paper", sides, tint=srgb(label_, "paper"))
    if cap:
        turned(p, [(0.0156, tall - 0.0045), (0.0130, tall + 0.0014), (0.0004, tall + 0.0020)], "chrome", sides, tint=srgb("#a8322a", "chrome"))
    else:
        turned(p, [(0.0120, tall), (0.0085, tall - 0.001), (0.0004, tall - 0.012)], "glaze", sides, tint=dim(t, 0.3))


def tub(p: Mesh) -> None:
    """Galvanised, sweating; what was a hill of ice at seven is a pond with floes."""
    own = np.random.default_rng(31)
    sides, h, r0, r1 = 42, 0.250, 0.225, 0.268
    a = np.arange(sides + 1) / sides * 2 * math.pi
    prof = [(r0, 0.0), (r0 + 0.010, 0.070), (r0 + 0.017, 0.077), (r0 + 0.015, 0.084), (r0 + 0.030, 0.178), (r0 + 0.037, 0.185), (r0 + 0.035, 0.192), (r1, h - 0.008), (r1 + 0.0075, h), (r1, h + 0.007), (r1 - 0.004, h)]
    wet = np.vstack([np.c_[np.outer((0.72 if z < 0.185 else 1.0) * (1 + 0.10 * np.sin(5 * a + z * 40) * np.sin(3 * a + 1.3)), ZINC[:3]), np.zeros(sides + 1)] for _, z in prof])
    turned(p, prof, "metal", sides, tint=np.clip(wet, 0, 1))  # type: ignore[arg-type]
    pond = 0.196
    ri = float(np.interp(pond, (0.0, h), (r0, r1))) - 0.004
    turned(p, [(r1 - 0.004, h), (ri, pond - 0.002)], "metal", sides, tint=dim(ZINC, 0.8))
    turned(p, [(ri + 0.001, pond), (0.0004, pond)], "glaze", sides, tint=srgb("#5c6a70", "glaze"))
    for s in (-1, 1):  # drop handles
        with at(p, (s * (r1 - 0.004), 0, h - 0.040), 90 * s):
            p.box((-0.050, -0.007, -0.016), (0.050, 0.004, 0.016), "metal", dim(ZINC, 0.9), skip="k")
            p.tube(bend([(-0.040, -0.010, 0.0), (-0.046, -0.022, -0.020), (-0.036, -0.026, -0.044), (0.036, -0.026, -0.044), (0.046, -0.022, -0.020), (0.040, -0.010, 0.0)], 2), 0.0042, "metal", 6, ZINC, caps=False)
    spots = ((-0.13, 0.05, 0.27, -14, 20), (-0.05, 0.14, 0.23, 9, -70), (0.05, 0.03, 0.27, 12, 40), (0.14, 0.10, 0.25, 16, 10), (0.10, -0.12, 0.27, 17, -60), (-0.03, -0.11, 0.23, -11, 80), (-0.15, -0.09, 0.25, 15, 200))
    for i, (x, y, tall, tip, yaw) in enumerate(spots):
        with at(p, (x, y, pond - 0.125 - 0.02 * (i % 3)), yaw, tip):
            beer(p, ("#3a1a0a", "#16361c", "#3a1a0a", "#3a1a0a", "#c8c8b8", "#16361c", "#3a1a0a")[i], tall, foot=0.10)
    for i in range(18):
        g, q = float(own.uniform(0, 6.28)), 0.225 * math.sqrt(float(own.uniform(0.02, 1)))
        c = np.array((q * math.cos(g), q * math.sin(g)))
        if min(math.dist(c, s[:2]) for s in spots) < 0.034:
            continue
        s = float(own.uniform(0.015, 0.024))
        with at(p, (*c, pond - 0.004 + 0.012 * (i % 3 == 0)), *map(float, own.uniform(-35, 35, 3) * (5, 1, 1))):
            p.bevel_box((-s, -s * 0.85, -s * 0.8), (s, s * 0.85, s * 0.8), s * 0.32, "ice", (0.82, 0.84, 0.82, 0))


def cups(p: Mesh, n: int, mouth_up: bool = False, sides: int = 15) -> None:
    """Paper cups pushed into one another, red with a white foot."""
    r0, r1, h, step = 0.0265, 0.0375, 0.092, 0.0125
    red, white = srgb("#b02a24", "paper"), srgb("#e6dfce", "paper")
    with at(p) if mouth_up else at(p, (0, 0, h + (n - 1) * step), pitch=180):
        k = (r1 - r0) / h
        turned(p, [(r0 - 0.001, 0.0), (r0, 0.0), (r0 + k * 0.022, 0.022)], "paper", sides, tint=white)
        turned(p, [(r0 + k * 0.022, 0.022), (r1 - 0.0006, h - 0.004)], "paper", sides, tint=red)
        for i in range(n):
            z = h + step * i
            if i:
                turned(p, [(r1 - 0.0012, z - step), (r1 - 0.0006, z - 0.004)], "paper", sides, tint=red)
            turned(p, [(r1 - 0.0006, z - 0.004), (r1 + 0.0024, z - 0.0018), (r1 - 0.0010, z)], "paper", sides, tint=white)
        top = h + step * (n - 1)
        if mouth_up:
            turned(p, [(r1 - 0.0010, top - 0.0004), (r0, top - h + 0.008), (0.0004, top - h + 0.007)], "paper", sides, tint=dim(white, 0.95))
        p.poly([(r0 * math.cos(-g), r0 * math.sin(-g), 0.003 if n else 0) for g in np.arange(sides) / sides * 2 * math.pi], "paper", dim(white, 0.85))


def bowl(p: Mesh, r: float, h: float, dye: Tint, mat: str = "glaze", sides: int = 26) -> None:
    turned(p, [(r * 0.50, 0.004), (r * 0.78, h * 0.42), (r * 0.995, h * 0.98), (r * 0.965, h * 1.005), (r * 0.76, h * 0.45)], mat, sides, tint=dye)


def pretzel(p: Mesh, k: float = 1.0) -> None:
    """Two loops and a twist, baked dark, lying."""
    t = np.linspace(0, 1, 13)
    way = np.array([(-0.010, -0.020), (-0.004, -0.004), (0.010, 0.006), (0.022, 0.014), (0.026, 0.0), (0.020, -0.015), (0.0, -0.021), (-0.020, -0.015), (-0.026, 0.0), (-0.022, 0.014), (-0.010, 0.006), (0.004, -0.004), (0.010, -0.020)])
    s = np.linspace(0, 1, len(way))
    q = np.c_[np.interp(t, s, way[:, 0]), np.interp(t, s, way[:, 1]), 0.0045 + 0.004 * np.exp(-(((t - 0.90) / 0.06) ** 2))] * k
    p.tube(q, 0.0042 * k, "glaze", 4, srgb("#7a3f16", "glaze"))


def oilcloth(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """Poinsettias on cream, wiped down for nineteen years; it hangs stiff, a pleat at each corner."""
    drop, cell = 0.215, 0.105
    x = tablecloth(p, x0, y0, x1, y1, TOP, drop, "plastic", srgb("#ded3b8", "plastic"), 12, cell, 0.12)

    def lines(a: float, b: float) -> np.ndarray:  # as things.tablecloth cuts it
        n = max(3, round((b - a) / (cell * 1.25)))
        out = np.linspace(0, drop, 5)[1:]
        return np.r_[a - out[::-1], a - 0.004, a + 0.035, np.linspace(a + 0.035, b - 0.035, n + 1)[1:-1], b - 0.035, b + 0.004, b + out]

    xs, ys = lines(x0, x1), lines(y0, y1)
    way = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)

    def onto(q: np.ndarray, off: float) -> np.ndarray:
        """Places on the cloth laid flat, where they have come to lie."""
        i, j = (np.clip(np.searchsorted(k, q[:, a]) - 1, 0, len(k) - 2) for a, k in ((0, xs), (1, ys)))
        u, v = ((q[:, a] - k[m]) / (k[m + 1] - k[m]) for a, k, m in ((0, xs, i), (1, ys, j)))
        u, v = u[:, None], v[:, None]
        mix = lambda g: g[j, i] * (1 - u) * (1 - v) + g[j, i + 1] * u * (1 - v) + g[j + 1, i] * (1 - u) * v + g[j + 1, i + 1] * u * v
        n = mix(way)
        inner = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1)
        return np.where(inner[:, None], np.c_[q, np.full(len(q), TOP + 0.002)] + (0, 0, off), mix(x) + n * (off + 0.0008))

    own = np.random.default_rng(8)
    red, dark, green, gold = (srgb(c, "plastic") for c in ("#a8202a", "#7c1620", "#3c5a34", "#c89a34"))
    leaf = np.array([(0.10, 0.0), (0.42, -0.23), (1.0, 0.0), (0.42, 0.23)])
    k = 0
    for gy in np.arange(y0 - 0.11, y1 + 0.02, 0.160):
        for gx in np.arange(x0 - 0.13, x1 + 0.16, 0.190):
            k += 1
            c = np.array((gx + (0.095 if round((gy - y0) / 0.160) % 2 else 0) + own.normal(0, 0.012), gy + own.normal(0, 0.012)))
            if not (x0 - drop + 0.06 < c[0] < x1 + drop - 0.06 and y0 - drop + 0.06 < c[1] < y1 + 0.05):
                continue
            if sum((c[0] < x0 + 0.02, c[0] > x1 - 0.02, c[1] < y0 + 0.02, c[1] > y1 - 0.02)) > 1:  # not in the pleats
                continue
            r, turn = float(own.uniform(0.042, 0.055)), float(own.uniform(0, 6.28))
            if any(math.dist(c, q) < e for q, e in (((0.30, -0.455), 0.20), ((-0.42, -0.34), 0.05), ((-0.18, -0.55), 0.03))):  # under what stands there
                continue
            v, f, t = [], [], []
            for n, long, tint, off, lay in ((2, 1.22, green, 0.4, 0.0003), (5, 1.0, red, 0.0, 0.0006), (2, 0.58, dark, 0.2, 0.0009)):
                for i in range(n):
                    g = turn + (i + off) * 2 * math.pi / n
                    m = np.array(((math.cos(g), math.sin(g)), (-math.sin(g), math.cos(g))))
                    f.append(tuple(range(len(v) * 1, len(v) + 4)))
                    v += list(onto(c + leaf @ m * r * long, lay))
                    t += [tint] * 4
            f.append(tuple(range(len(v), len(v) + 4)))
            v += list(onto(c + np.array(((0, -1), (1, 0), (0, 1), (-1, 0))) * r * 0.11, 0.0012))
            t += [gold] * 4
            p.add(np.array(v), f, "plastic", np.array(t))


def bar(a: Asset) -> None:
    """The church hall's folding table along the wall: ice, cups, things to crunch, an opener on a string because it always walked off. Over it a shelf with the last bottles of his round, and a workman's lamp on a nail."""
    p = a.near
    own = np.random.default_rng(5)
    x0, x1, y0, y1 = -0.915, 0.915, -0.835, -0.115
    with on(p, "W", X0, TABLE):
        p.box((x0 + 0.036, y0 + 0.036, TOP - 0.034), (x1 - 0.036, y1 - 0.036, TOP - 0.008), "oak", (0.5, 0.45, 0.4, 0), skip="t")
        iron = srgb("#4a4640", "metal")
        for s in (-1, 1):  # legs of pipe that fold under it
            x = s * 0.72
            for y in (y0 + 0.09, y1 - 0.09):
                p.tube([(x, y, 0.004), (x, y, TOP - 0.03)], 0.0125, "metal", 10, iron)
                turned(p, [(0.0155, 0), (0.0160, 0.004), (0.0145, 0.024)], "rubber", 10, (x, y, 0))
            for z in (0.16, TOP - 0.05):
                p.tube([(x, y0 + 0.09, z), (x, y1 - 0.09, z)], 0.0095, "metal", 8, iron, caps=False)
            p.tube([(x, (y0 + y1) / 2, TOP - 0.05 - 0.22), (x - s * 0.30, (y0 + y1) / 2, TOP - 0.032)], 0.0070, "metal", 7, iron)
            p.tube([(x, y0 + 0.09, TOP - 0.27), (x, y1 - 0.09, TOP - 0.27)], 0.0070, "metal", 7, iron, caps=False)
        a.solid_box(x0, y0, x1, y1, TOP)
        oilcloth(p, x0, y0, x1, y1)
        z = TOP + 0.0026
        with at(p, (0.30, -0.455, z), 20):
            tub(p)
            a.sound("ice", (0, 0, 0.2))
        for x, y, n, up in ((-0.77, -0.30, 6, False), (-0.70, -0.44, 1, True)):
            with at(p, (x, y, z), 40 * n):
                cups(p, n, up)
        with at(p, (-0.52, -0.66, z + 0.0365), 25, pitch=95.5):  # one has been knocked over
            cups(p, 1, True)
        with at(p, (-0.42, -0.34, z)):
            bowl(p, 0.125, 0.070, srgb("#b9852f", "glaze"))
            turned(p, [(0.112, 0.052), (0.070, 0.066), (0.0004, 0.072)], "glaze", 18, tint=srgb("#5c2f12", "glaze"))
            for k in range(6):
                g, q = 2.4 * k, 0.034 * math.sqrt(k)
                with at(p, (q * math.cos(g), q * math.sin(g), 0.0715 - q * 0.13), math.degrees(g), *map(float, own.uniform(-14, 14, 2))):
                    pretzel(p, 1.25)
        with at(p, (-0.19, -0.70, z + 0.0006), 130):
            pretzel(p)
        with at(p, (-0.18, -0.55, z)):
            bowl(p, 0.088, 0.055, (0.50, 0.42, 0.36, 0), "walnut", 24)
            turned(p, [(0.074, 0.034), (0.0004, 0.042)], "walnut", 14, tint=(0.3, 0.24, 0.2, 0))
            for i in range(7):
                g, q = i * 2.4, 0.024 * math.sqrt(i)
                nut = ("#a8743c", "#7a4a26", "#8a5a34")[i % 3]
                with at(p, (q * math.cos(g), q * math.sin(g), 0.050 - q * 0.10), 50 * i, 30 * (i % 3)):
                    ball(p, (0, 0, 0), 0.0145 if i % 3 else 0.0105, "oak", srgb(nut, "oak"), 8, 4, 1.2)
        for i, (x, y, kind, house, full, drink) in enumerate(((0.80, -0.38, "tall", "ladder", 0.7, "ginger"),)):
            with at(p, (x, y, z), 20 + 25 * i):
                glass(p, kind, house, full, drink, 14, seed=i + 20)
        with at(p, (0.655, -0.25, z), 70):
            beer(p, "#3a1a0a", 0.25, cap=False, label_="#cdbb8c")
        for i, (x, y) in enumerate(((0.02, -0.74), (0.06, -0.69), (0.62, -0.72))):  # caps where they fell
            with at(p, (x, y, z), 30 * i):
                turned(p, [(0.0156, 0.0), (0.0132, 0.0058), (0.0004, 0.0062)], "chrome", 12, tint=srgb(("#a8322a", "#c8a23c", "#a8322a")[i], "chrome"))
        napkin(p, 0.815, -0.185, z, 0.13, "#b4242a", 4, 20)
        for k in range(5):  # a pile of clean ones
            with at(p, (-0.52, -0.21, z + 0.0032 * k), 3 * math.sin(k * 4)):
                p.box((-0.062, -0.062, 0), (0.062, 0.062, 0.0030), "paper", srgb("#2f6a3e" if k % 2 else "#357446", "paper"), skip="b" if k == 4 else "bt")
        # The shelf, on the studs
        first, sz = len(p.faces), 1.600
        out = -(STUD - X0)
        wood = dim(PINE, 0.86)
        p.bevel_box((-0.64, out - 0.235, sz - 0.020), (0.90, out - 0.0005, sz), 0.003, "oak", wood)
        for x in (-0.49, 0.74):
            p.box((x - 0.019, out - 0.034, sz - 0.30), (x + 0.019, out, sz - 0.020), "oak", dim(wood, 0.9), skip="kt")
            p.box((x - 0.019, out - 0.215, sz - 0.056), (x + 0.019, out - 0.034, sz - 0.020), "oak", dim(wood, 0.9), skip="kt")
            with at(p, (x, out - 0.034, sz - 0.275), pitch=41):
                p.box((-0.017, -0.020, 0.0), (0.017, 0.014, 0.265), "oak", dim(wood, 0.82), skip="t")
        grained(p, first)
        for k in range(7):
            with at(p, (-0.565 + 0.101 * k, out - 0.125 + 0.010 * math.sin(k * 2.2), sz + 0.0004)):
                empty(p)
        with at(p, (0.215, out - 0.12, sz + 0.0004), 200):  # coffee tin, now screws
            tin(p, 0.052, 0.135, "coffee")
        with at(p, (0.345, out - 0.13, sz + 0.0004), 30):
            tin(p, 0.060, 0.110, "")
        with at(p, (0.655, out - 0.118, sz + 0.0004), 2):
            red = srgb("#96241e", "enamel")
            soft(p, (-0.19, -0.085, 0), (0.19, 0.085, 0.105), 0.004, "enamel", red, "b", once=True)
            o = [(-0.0865, 0.105), (-0.0865, 0.118), (-0.050, 0.158), (0.050, 0.158), (0.0865, 0.118), (0.0865, 0.105)]
            v = np.array([(x, y, zz) for x in (-0.1915, 0.1915) for y, zz in o])
            p.add(v, [(i, 6 + i, 7 + i, i + 1)[::1] for i in range(5)] + [tuple(range(6))[::-1], tuple(range(6, 12))], "enamel", red)
            p.tube(bend([(-0.062, 0, 0.158), (-0.058, 0, 0.180), (0.0, 0, 0.186), (0.058, 0, 0.180), (0.062, 0, 0.158)], 2), 0.0052, "chrome", 8, STEEL)
            for x in (-0.11, 0.11):
                p.box((x - 0.013, -0.0905, 0.080), (x + 0.013, -0.085, 0.120), "chrome", STEEL, skip="kb")
        # An opener on a string from a nail in the shelf
        x, y = 0.0, out - 0.235
        p.tube([(x, y + 0.02, sz - 0.010), (x, y - 0.014, sz - 0.008)], 0.0017, "metal", 6, IRON)
        p.tube([(x, y - 0.010, sz - 0.010), (x + 0.002, y - 0.012, 1.30), (x, y - 0.012, 1.085)], 0.0012, "cloth_plain", 4, srgb("#cfc6ac", "cloth_plain"), caps=False)
        with at(p, (x, y - 0.012, 1.082), 35, roll=4):
            o = [(-0.0065, 0.0), (-0.0075, -0.075), (-0.019, -0.088), (-0.020, -0.112), (-0.010, -0.123), (0.010, -0.123), (0.020, -0.112), (0.019, -0.088), (0.0075, -0.075), (0.0065, 0.0)]
            loops(p, [np.array([(u, s * 0.0011, w) for u, w in o]) for s in (1, -1)], "chrome", STEEL, smooth=False, cap=True, first=True)
            p.poly([(0.010 * math.cos(g), -0.0013, -0.104 + 0.0095 * math.sin(g)) for g in np.arange(12) * math.pi / 6], "plastic", (0.03, 0.03, 0.03, 0))
        lamp_at = (0.33, out - 0.262, 1.355)
        p.tube([(0.33, out - 0.21, sz - 0.012), (0.33, out - 0.275, sz - 0.004)], 0.0022, "metal", 6, IRON)
        caged(a, lamp_at, sz - 0.006)
    outlet(p, "W", STUD, 4.72, 1.13)
    with on(p, "W", STUD, 4.72, 1.13):
        p.box((-0.030, -0.0005, -0.052), (0.030, 0.040, 0.052), "metal", ZINC, skip="fk")
        q = plug(p, False, "#1c1c1f", 1)
    top = (X0 - out + 0.262, TABLE + 0.33, 1.512)
    wire(p, [q, (STUD + 0.034, 4.715, 1.30), (STUD + 0.05, 4.64, 1.40), (STUD + 0.10, 4.52, 1.44), (STUD + 0.19, 4.40, 1.545), (top[0] - 0.004, top[1] + 0.012, 1.560), (top[0] + 0.012, top[1] - 0.006, 1.545), top], "#1c1c1f", 0.0040, 5, 3)
    # Under it, out of the way: the wire carriers
    with at(p, (X0 + 0.52, 3.86, 0.0), 84):
        carrier(p)
        for i, j in ((0, 0), (0, 1), (1, 0), (2, 1)):
            with at(p, ((i - 1) * 0.098, (j - 0.5) * 0.098, 0.0095)):
                empty(p, 12)
    # What drips off the cloth
    damp, wet = dim(srgb("#8a8379", "concrete"), 0.74), dim(srgb("#8a8379", "concrete"), 0.56)
    for x, y, r, s, k in ((-9.02, 4.33, 0.170, 2, 0.75), (-8.80, 4.20, 0.050, 5, 0.9), (-9.12, 4.62, 0.036, 7, 1.0), (-8.72, 4.42, 0.022, 3, 1.0), (-8.93, 4.02, 0.028, 9, 1.0), (-8.66, 4.28, 0.012, 4, 1.0)):
        o = blob(x, y, r, s, 26 if r > 0.1 else 12, k)
        # Water on concrete darkens it by a third, more in the middle than where it has drawn into the rim.
        rings = [np.array([(x + (u - x) * k_, y + (v - y) * k_, 0.0016) for u, v in o]) for k_ in (1.0, 0.86, 0.55)]
        n_ = len(o)
        tints = np.array([(*c[:3], a_) for c, a_ in ((dim(damp, 1.22), 0.12), (damp, 0.45), (wet, 0.8)) for _ in range(n_)])
        p.add(np.vstack(rings), [(j * n_ + i, j * n_ + (i + 1) % n_, (j + 1) * n_ + (i + 1) % n_, (j + 1) * n_ + i) for j in range(2) for i in range(n_)] + [tuple(range(2 * n_, 3 * n_))], "concrete", tints, smooth=True)


def tin(p: Mesh, r: float, h: float, print_: str) -> None:
    """A can with its lid on."""
    turned(p, [(r + 0.001, 0.0), (r, 0.006), (r, h - 0.006), (r + 0.0015, h - 0.002), (r - 0.004, h - 0.001), (r - 0.005, h - 0.004), (0.0004, h - 0.004)], "metal", 24, tint=ZINC)
    if print_:
        covered(p, "wares", print_, 2 * math.pi * r, h - 0.018, lambda u, v: np.c_[(r + 0.0006) * np.sin(2 * math.pi * u), -(r + 0.0006) * np.cos(2 * math.pi * u), 0.008 + v * (h - 0.018)], 24, 1)


def reflector(a: Asset, much: float) -> None:
    """A mechanic's lamp, its bulb's middle at the origin, its mouth down: a spun reflector under a black socket."""
    p = a.near
    turned(p, [(0.0125, 0.158), (0.0190, 0.148), (0.0195, 0.080), (0.0240, 0.074), (0.0240, 0.060)][::-1], "plastic", 14, tint=BLACK)
    turned(p, [(0.024, 0.066), (0.040, 0.062), (0.067, 0.043), (0.088, 0.010), (0.100, -0.030), (0.1035, -0.033)][::-1], "metal", 28, tint=srgb("#b9bbb8", "metal"))
    turned(p, [(0.004, 0.060), (0.038, 0.058), (0.064, 0.040), (0.085, 0.008), (0.0985, -0.030), (0.1035, -0.033)], "enamel", 28, tint=srgb("#e8e2d0", "enamel"))
    light_bulb(p, (0, 0, -0.012), 7.0, 0.030, True, 12)
    a.lamp("ceiling", (0, 0, -0.020), much, size=0.035, room="garage")


def caged(a: Asset, where: Sequence[float], nail: float) -> None:
    """One of them with a cage of wire before its bulb, hung on a nail by its hook."""
    p = a.near
    with at(p, tuple(where)):
        reflector(a, 0.20)
        for k in range(6):
            g = math.pi * k / 3 + 0.3
            c, s = math.cos(g), math.sin(g)
            p.tube(bend([(0.101 * c, 0.101 * s, -0.026), (0.097 * c, 0.097 * s, -0.065), (0.066 * c, 0.066 * s, -0.098), (0.024 * c, 0.024 * s, -0.108)], 2), 0.0019, "chrome", 3, STEEL, caps=False)
        for r, z in ((0.090, -0.0745), (0.024, -0.108)):
            t = np.linspace(0, 2 * math.pi, 25 if r > 0.05 else 13)
            p.tube(np.c_[r * np.cos(t), r * np.sin(t), np.full(len(t), z)], 0.0019, "chrome", 3, STEEL, caps=False)
        top = nail - where[2]
        p.tube(bend([(0.0195, 0, 0.120), (0.026, 0, 0.150), (0.024, 0.004, top - 0.020), (0.010, 0.006, top + 0.006), (0.0, 0.006, top + 0.0045), (-0.010, 0.006, top - 0.008)], 2), 0.0022, "chrome", 5, STEEL, caps=False)


SPOT, ON = (-6.822, 2.12, 2.128), (-8.72, 1.35, 0.55)
"""Where the band's lamp is clamped, under the right hand track of the big door, and what it is turned to. Whoever comes in from the kitchen sees its back."""


def footlight(a: Asset) -> None:
    """Another from his workshop, clamped to the track and turned on the drums."""
    p = a.near
    way = np.subtract(ON, SPOT)
    way /= np.linalg.norm(way)
    with aimed(p, tuple(np.array(SPOT) + way * 0.196), tuple(-way)):
        reflector(a, 0.30)
        p.tube([(0, 0, 0.156), (0, 0, 0.196)], 0.0055, "chrome", 8, STEEL)
        back = p.world((0.012, 0, 0.150))
    with at(p, SPOT):  # two jaws, a spring between their grips
        ball(p, (0, 0, 0), 0.0125, "chrome", STEEL, 10, 6)
        for s in (-1, 1):
            p.bevel_box((s * 0.0225 - 0.0035, -0.016, 0.004), (s * 0.0225 + 0.0035, 0.016, 0.076), 0.0015, "metal", IRON)
        p.box((-0.026, -0.016, -0.002), (0.026, 0.016, 0.005), "metal", IRON)
        wing(p, (0.026, 0, 0.020), (1, 0, 0))
    with on(p, "E", G, 1.42, 0.58):
        q = plug(p, False, "#1c1c1f", 1)
    wire(p, [q, (G - 0.030, 1.42, 0.72), (G - 0.010, 1.43, 0.95), (G - 0.008, 1.47, 1.50), (G - 0.012, 1.60, 1.95), (G - 0.060, 1.86, 2.215), (SPOT[0] - 0.005, 1.99, 2.206), (SPOT[0] - 0.055, 2.11, 2.150), back], "#1c1c1f", 0.0038, 5, 3)


def plug(p: Mesh, lower: bool = True, hue: str = "#17171a", turn: int = -1) -> np.ndarray:
    """small.plugged for a third of its triangles: a moulded body in the socket, a sleeve, its flex leaving down (turn 1: up)."""
    z, t = -0.022 if lower else 0.022, srgb(hue, "plastic")
    p.bevel_box((-0.0110, -0.0290, z - 0.0118), (0.0110, -0.0062, z + 0.0118), 0.0036, "plastic", t)
    p.tube([(0, -0.0205, z + turn * 0.009), (0, -0.0205, z + turn * 0.0235)], [0.0056, 0.0036], "plastic", 8, t)
    return p.world((0, -0.0205, z + turn * 0.022))


def milkman(p: Mesh) -> None:
    """His cap, white, on the nail where it has hung since the dairy shut; a stepladder beside it, hung up folded."""
    with on(p, "W", STUD, 5.13, 1.70):
        p.tube([(0, 0.002, 0.0), (0, -0.075, 0.006)], 0.0022, "metal", 6, IRON)
        with at(p, (0.0, -0.092, -0.084), pitch=-82), at(p, yaw=180):
            n = 26
            a = np.arange(n) / n * 2 * math.pi
            ring = lambda rx, ry, z, lift=0.0: np.c_[rx * np.cos(a), ry * np.sin(a), z - lift * np.sin(a)]
            white, black = srgb("#d9d6cc", "cloth_plain"), srgb("#15151a", "car")
            loops(p, [ring(0.079, 0.096, 0.0), ring(0.0795, 0.0965, 0.036)], "car", black)
            loops(p, [ring(0.0795, 0.0965, 0.036), ring(0.090, 0.107, 0.048, 0.006), ring(0.116, 0.130, 0.070, 0.016), ring(0.119, 0.133, 0.075, 0.017), ring(0.110, 0.124, 0.081, 0.016), ring(0.050, 0.060, 0.079, 0.012), ring(0.002, 0.002, 0.076, 0.0)], "cloth_plain", white, cap=True)
            loops(p, [ring(0.076, 0.093, 0.0)[::-1], ring(0.076, 0.093, 0.040)[::-1], ring(0.100, 0.115, 0.066)[::-1], ring(0.002, 0.002, 0.068)[::-1]], "cloth_plain", dim(srgb("#6a5a48", "cloth_plain"), 1), cap=True)
            loops(p, [ring(0.079, 0.096, 0.0)[::-1], ring(0.076, 0.093, 0.0)[::-1]], "car", srgb("#4a3020", "car"))
            u = np.linspace(-1.10, 1.10, 13)
            rim = np.c_[0.0800 * np.sin(u), -0.0970 * np.cos(u), 0 * u + 0.006]
            out = np.c_[0.0900 * np.sin(u), -0.0970 * np.cos(u) - 0.056 * np.cos(u * 1.42).clip(0), 0.006 - 0.026 * np.cos(u)]
            m = len(u)
            for s, z in ((1, 0.0012), (-1, -0.0012)):
                p.add(np.vstack([out, rim]) + (0, 0, z), [(i, i + 1, m + i + 1, m + i)[::s] for i in range(m - 1)], "car", black, smooth=True)
            p.tube(np.c_[0.082 * np.sin(u), -0.0995 * np.cos(u), 0 * u + 0.012], 0.0026, "chrome", 5, BRASS)
            with at(p, (0, -0.100, 0.028), pitch=78):
                turned(p, [(0.0145, 0.0), (0.0135, 0.0025), (0.0004, 0.0035)], "chrome", 14, tint=BRASS)
    first = len(p.faces)
    wood: Tint = (0.62, 0.62, 0.62, 0.1)
    with on(p, "W", STUD, 5.78, 0.16), at(p, (0, -0.004, 0)):
        for s in (-1, 1):
            for z in (1.44,):
                p.tube([(s * 0.10, 0.010, z), (s * 0.10, -0.130, z + 0.012)], 0.0032, "metal", 6, IRON)
            with at(p, roll=-s * 2.2):
                p.box((s * 0.215 - 0.011, -0.112, 0.0), (s * 0.215 + 0.011, -0.040, 1.50), "oak", wood)
                p.box((s * 0.190 - 0.010, -0.036, 0.0), (s * 0.190 + 0.010, -0.002, 1.42), "oak", dim(wood, 0.85), skip="b")
        for k in range(5):
            z, half = 0.24 + 0.27 * k, 0.205 - 0.0104 * k
            p.box((-half, -0.110, z), (half, -0.030, z + 0.020), "oak", dim(wood, 1.0 + 0.05 * math.sin(3 * k)), skip="lr")
        p.box((-0.185, -0.155, 1.490), (0.185, -0.002, 1.512), "oak", wood)
        for z in (0.35, 1.02):
            p.box((-0.188, -0.022, z), (0.188, -0.004, z + 0.045), "oak", dim(wood, 0.85), skip="lr")
    grained(p, first)


# --- The cards
CARDS, CARDS_TURN = (-8.05, 6.03), 5.0
BOARD_Z = 0.705
CARD = (0.0635, 0.0889)


def lying_card(p: Mesh, x: float, y: float, z: float, turn: float) -> None:
    """One, on its face."""
    with at(p, (x, y, z), turn, pitch=-90):
        hang(p, "wares", "playing_card", *CARD, 0.0)


def heart(p: Mesh, x: float, z: float, r: float, y: float, t: Tint, down: bool = False) -> None:
    """A pip, r half as high as it is."""
    a = np.linspace(0, math.pi, 11 if r > 0.01 else 8)
    half = np.c_[16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)] / 16.0
    s = -1 if down else 1
    for e in (1, -1):
        q = [(x + s * e * u * r * 0.94, y, z + s * (v * r + 0.04 * r)) for u, v in half]
        p.poly(q[::-1] if e > 0 else q, "paper", t)


def face(p: Mesh, rank: str) -> None:
    """Its front, middle at the origin, toward -y: ours, plain; where others print a king there is his crown."""
    w, h = CARD
    red, blue, gold, black = (srgb(c, "paper") for c in ("#b0141c", "#25407c", "#c99a2e", "#1c1a1c"))
    o = oblong(-w / 2, -h / 2, w / 2, h / 2, 0.0036, 3)
    p.poly([(x, 0.0, z) for x, z in o], "paper", (0.98, 0.95, 0.88, 0))
    y = -0.00012
    for down in (False, True):
        with at(p, roll=180 if down else 0):
            u = -w / 2 + 0.0070
            tall = 0.0105
            if rank == "10":
                with at(p, (u - 0.0046, 0, h / 2 - 0.0165)):
                    lettered(p, "1", tall, y, red, 0.17, "paper")
                with at(p, (u - 0.0010, 0, h / 2 - 0.0165), scale=(0.8, 1, 1)):
                    lettered(p, "0", tall, y, red, 0.17, "paper")
            elif rank == "Q":
                with at(p, (u - 0.0034, 0, h / 2 - 0.0165)):
                    lettered(p, "O", tall, y, red, 0.17, "paper")
                    p.poly([(0.0042, y - 0.0001, 0.0034), (0.0062, y - 0.0001, -0.0010), (0.0080, y - 0.0001, -0.0002), (0.0056, y - 0.0001, 0.0042)], "paper", red)
            else:
                with at(p, (u - 0.0034, 0, h / 2 - 0.0165)):
                    lettered(p, rank, tall, y, red, 0.17, "paper")
            heart(p, u, h / 2 - 0.0235, 0.0036, y, red)
    if rank == "A":
        heart(p, 0, 0, 0.0125, y, red)
    elif rank == "10":
        for s in (-1, 1):
            for k in range(4):
                z = 0.0315 - 0.021 * k
                heart(p, s * 0.0125, z, 0.0054, y, red, z < 0)
        for z in (0.021, -0.021):
            heart(p, 0, z, 0.0054, y, red, z < 0)
    else:
        bx, bz, line = 0.0185, 0.0355, 0.0005
        for a_, b_ in ((-bx, -bx + line), (bx - line, bx)):
            quad(p, a_, -bz, b_, bz, "paper", blue, y)
        for a_, b_ in ((-bz, -bz + line), (bz - line, bz)):
            quad(p, -bx, a_, bx, b_, "paper", blue, y)
        for down in (False, True):
            with at(p, roll=180 if down else 0):
                heart(p, -bx + 0.0065, bz - 0.0068, 0.0046, y - 0.0001, red)
                shape = lambda pts, t, d=0.0002: p.poly([(a_, y - d, b_) for a_, b_ in pts], "paper", t)
                if rank == "K":  # five points, a band with stones
                    for k in range(-2, 3):
                        c = 0.0055 * k
                        shape([(c - 0.0034, 0.011), (c + 0.0034, 0.011), (c * 1.18, 0.0225 - 0.0012 * abs(k))], gold)
                        shape([(c * 1.18 + 0.0014 * math.cos(g), 0.0232 - 0.0012 * abs(k) + 0.0014 * math.sin(g)) for g in np.arange(8) * math.pi / 4], red, 0.0003)
                    shape([(-0.0145, 0.0060), (0.0145, 0.0060), (0.0145, 0.0112), (-0.0145, 0.0112)], blue, 0.0003)
                    for k in range(-2, 3):
                        shape([(0.0055 * k + a_, 0.0086 + b_) for a_, b_ in ((-0.0014, 0), (0, -0.0017), (0.0014, 0), (0, 0.0017))], gold, 0.0004)
                elif rank == "Q":  # a low one, three leaves, pearls
                    for k in range(-1, 2):
                        c = 0.0088 * k
                        shape([(c - 0.0044, 0.0105), (c + 0.0044, 0.0105), (c + 0.0030, 0.0165), (c, 0.0215 - 0.002 * abs(k)), (c - 0.0030, 0.0165)], gold)
                    for k in range(-2, 3):
                        shape([(0.0063 * k + 0.0013 * math.cos(g), 0.0128 + 0.0013 * math.sin(g)) for g in np.arange(8) * math.pi / 4], (0.98, 0.95, 0.88, 0), 0.0003)
                    shape([(-0.0145, 0.0068), (0.0145, 0.0068), (0.0145, 0.0106), (-0.0145, 0.0106)], red, 0.0003)
                else:  # his hat with a feather
                    shape([(-0.0125, 0.0068), (0.0125, 0.0068), (0.0110, 0.0110), (-0.0110, 0.0110)], blue, 0.0003)
                    shape([(-0.0095, 0.0110), (0.0095, 0.0110), (0.0070, 0.0178), (0.0, 0.0198), (-0.0070, 0.0178)], red)
                    shape([(0.0058, 0.0110), (0.0095, 0.0150), (0.0150, 0.0265), (0.0095, 0.0235), (0.0062, 0.0170)], gold, 0.0004)
        k = 0.0006
        p.poly([(-bx, y - 0.0002, -0.0045 - k), (bx, y - 0.0002, 0.0045 - k), (bx, y - 0.0002, 0.0045 + k), (-bx, y - 0.0002, -0.0045 + k)], "paper", black)


def flush(p: Mesh) -> None:
    """Ten, knave, queen, king and ace of hearts, fanned as a hand held them and stood against a mug. Origin on the table under the fan's middle, its faces to -y."""
    w, h = CARD
    turns = (22.0, 11.0, 0.0, -11.0, -22.0)
    foot = -0.052
    with at(p, pitch=-19):
        for k, (rank, g) in enumerate(zip(("10", "J", "Q", "K", "A"), turns, strict=True)):
            a = math.radians(g)
            c = np.array((-math.sin(a), math.cos(a))) * (h / 2 + 0.010) + np.array((0.0, foot + 0.052))
            low = min(c[1] + (sx * w / 2) * math.sin(a) * -1 - h / 2 * math.cos(a) for sx in (-1, 1))
            lift = max(0.0, 0.0006 - low)
            with at(p, (c[0] * 1.10, -0.0009 * k, c[1] + lift), roll=-g):
                face(p, rank)
                with at(p, (0, 0.0003, 0), 180):
                    hang(p, "wares", "playing_card", w - 0.0012, h - 0.0012, 0.0)


def cane(p: Mesh) -> None:
    """The grandfather's cane, hooked over the chair he was on."""
    t = np.linspace(0, math.pi, 8)
    crook = np.c_[0 * t, 0.040 - 0.040 * np.cos(t) + 0.0, 0.040 * np.sin(t)][::-1]
    line = np.vstack([crook, [(0.004, 0.0, -0.20), (0.010, 0.0, -0.55), (0.014, 0.0, -0.80)]])
    p.tube(line, 0.0095, "walnut", 10, (0.40, 0.28, 0.22, 0.05))
    turned(p, [(0.0004, -0.822), (0.0110, -0.820), (0.0118, -0.798), (0.0098, -0.795)], "rubber", 10, (0.014, 0, 0))
    turned(p, [(0.0101, -0.075), (0.0106, -0.072), (0.0106, -0.050), (0.0101, -0.047)], "chrome", 12, (0.001, 0, 0), srgb("#c79a34", "chrome"))


def card_table(a: Asset) -> None:
    """Five were playing. Four put their cards down; the fifth stood his against his mug, for he meant to be back in a moment, and with these cards who would not. From where the others sat one sees only backs."""
    p = a.near
    own = np.random.default_rng(52)
    half, z = 0.43, BOARD_Z
    with at(p, (*CARDS, 0), CARDS_TURN):
        vinyl, rim = srgb("#5c3a28", "car"), srgb("#8a7a5c", "metal")
        o = lambda g, zz: raise_(oblong(-half + g, -half + g, half - g, half - g, 0.030 - min(g, 0.02), 4), zz)
        loops(p, [o(0.004, z - 0.036), o(0.0, z - 0.033), o(0.0, z - 0.004), o(0.004, z - 0.0005), o(0.016, z - 0.0005)], "metal", rim, first=True)
        loops(p, [o(0.016, z - 0.0005), o(0.019, z)], "car", vinyl, cap=True)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube([(sx * (half - 0.045), sy * (half - 0.045), z - 0.034), (sx * (half - 0.020), sy * (half - 0.020), 0.012)], 0.0105, "metal", 10, rim, caps=False)
                turned(p, [(0.0135, 0.0), (0.0140, 0.004), (0.0125, 0.024)], "rubber", 10, (sx * (half - 0.020), sy * (half - 0.020), 0))
        a.solid_box(-half, -half, half, half, z)
        up = z + 0.0006
        for i, (x, y, turn) in enumerate(((-0.21, -0.28, 6), (0.17, -0.27, -14), (0.30, 0.02, 82), (-0.30, 0.05, -97))):
            for k in range(5):  # hands face down, each let go in its own way
                spread_ = (0.0035, 0.012, 0.005, 0.009)[i]
                c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
                u, v = spread_ * (k - 2) + float(own.normal(0, 0.0015)), float(own.normal(0, 0.002))
                lying_card(p, x + c * u - s * v, y + s * u + c * v, up + 0.00055 * k, turn + float(own.normal(0, 2)) - 2.5 * (k - 2) * (i % 2))
        with at(p, (0.045, 0.155, z), 18):  # what is left of the pack, its top card half dealt
            p.box((-CARD[0] / 2, -CARD[1] / 2, 0.0002), (CARD[0] / 2, CARD[1] / 2, 0.0088), "paper", ink("#d8d0bc"), skip="bt")
            lying_card(p, 0, 0, 0.0090, 0)
            lying_card(p, 0.022, -0.012, 0.0096, -9)
        # The stake: buttons and matches, for nobody here would take another's money
        dyes = ("#c8b48c", "#8c2a24", "#26405e", "#d8d2c2", "#3c5a3a", "#c89a34", "#5a3a24", "#1c1c20")
        for i in range(14):
            q = 0.050 * math.sqrt(float(own.random()))
            g, r = i * 2.4, float(own.uniform(0.0055, 0.0115))
            t = srgb(dyes[int(own.integers(8))], "plastic")
            with at(p, (-0.02 + q * math.cos(g), -0.055 + q * 0.8 * math.sin(g), up + (0.0034 if q < 0.024 else 0.0) + 0.0001 * i), 40 * i, float(own.normal(0, 5)) if q < 0.024 else 0):
                turned(p, [(r, 0.0004), (r * 0.94, 0.0026), (r * 0.72, 0.0021)], "plastic", 10, tint=t)
                p.poly([(r * 0.72 * math.cos(q), r * 0.72 * math.sin(q), 0.0021) for q in np.arange(10) / 10 * 2 * math.pi], "plastic", t)
                for e in (-1, 1):
                    disc(p, (e * r * 0.24, 0, 0.00225), r * 0.12, "plastic", dim(t, 0.12), 4)
        for i in range(11):
            g = float(own.uniform(0, 360))
            q = 0.070 * math.sqrt(float(own.uniform(0.1, 1)))
            with at(p, (-0.02 + q * math.cos(i * 2.1), -0.055 + 0.8 * q * math.sin(i * 2.1), up + 0.0038 * (i % 3) + 0.0002), g, float(own.normal(0, 1.5))):
                p.box((-0.021, -0.001, 0), (0.021, 0.001, 0.002), "oak", (0.82, 0.95, 1.0, 0), skip="b")
                p.box((0.0195, -0.0016, -0.0002), (0.0240, 0.0016, 0.0028), "paper", srgb("#8a1a18", "paper"))
        with at(p, (0.13, -0.075, up), -30):
            p.box((-0.028, -0.018, 0), (0.028, 0.018, 0.0125), "paper", ink("#a83020"), skip="b")
            with at(p, (0, 0, 0.0127), pitch=-90):
                hang(p, "wares", "matches", 0.056, 0.036, 0.0)
        # The score: his sum, and the teacher's
        with at(p, (-0.335, -0.325, up), 24):
            p.box((-0.048, -0.074, 0), (0.048, 0.074, 0.007), "paper", (0.92, 0.88, 0.74, 0), skip="b")
            p.box((-0.0482, 0.062, 0), (0.0482, 0.0745, 0.0076), "paper", ink("#7a2a24"), skip="b")
            with at(p, (0, 0, 0.0074), pitch=-90):
                lead, red = ink("#3c3a40"), ink("#b81c1c")
                for k, n in enumerate(("45", "120", "85", "60")):
                    with at(p, (0.012 - 0.0085 * (len(n) - 2), 0, 0.044 - 0.017 * k)):
                        lettered(p, n, 0.0105, -0.0001, lead, 0.10, "paper")
                quad(p, -0.012, -0.0135, 0.034, -0.0125, "paper", lead, -0.0002)
                with at(p, (0.0035, 0, -0.030)):
                    lettered(p, "300", 0.0105, -0.0001, lead, 0.10, "paper")
                p.poly([(0.000, -0.0008, -0.0290), (0.033, -0.0008, -0.0215), (0.033, -0.0008, -0.0200), (0.000, -0.0008, -0.0275)], "paper", red)
                with at(p, (0.0000, 0, -0.052)):
                    lettered(p, "310", 0.0135, -0.0001, red, 0.10, "paper")
        pencil(p, -0.245, -0.385, 12, "#b0201c", 0.135, up + 0.0036)
        for i, (x, y) in enumerate(((0.335, -0.300), (0.379, -0.281))):  # two who came together, and say they only teach at one school
            with at(p, (x, y, up), 30 + 100 * i):
                glass(p, "sherry", "candles", (0.45, 0.30)[i], "sherry", 14, seed=i + 2)
        # Peanuts
        shell_ = srgb("#b98a52", "oak")
        nut = [(0.0004, -0.0170), (0.0062, -0.0110), (0.0050, 0.0), (0.0068, 0.0095), (0.0004, 0.0170)]
        with at(p, (-0.285, 0.300, up)):
            bowl(p, 0.078, 0.042, srgb("#7c8f6a", "glaze"), sides=24)
            turned(p, [(0.062, 0.024), (0.0004, 0.030)], "oak", 12, tint=dim(shell_, 0.7))
            for i in range(7):
                q = 0.018 * math.sqrt(i * 1.3)
                with at(p, (q * math.cos(i * 2.4), q * math.sin(i * 2.4), 0.037 - q * 0.12), 47 * i, 82 + 8 * (i % 3)):
                    turned(p, nut, "oak", 7, tint=dim(shell_, 0.9 + 0.07 * (i % 4)))
        for i, (x, y) in enumerate(((-0.17, 0.25), (0.05, -0.355), (0.08, -0.34))):  # opened
            with at(p, (x, y, up + 0.0058), 70 * i), at(p, pitch=90):
                h_ = nut[: 3 + i % 2]
                n = 6
                g = np.linspace(0.1, math.pi - 0.1, n) + math.pi
                v = np.array([(r * math.cos(q), -r * math.sin(q) * -1.0, s) for r, s in h_ for q in g])
                f = [(j * n + k, j * n + k + 1, (j + 1) * n + k + 1, (j + 1) * n + k) for j in range(len(h_) - 1) for k in range(n - 1)]
                both_sides(p, v, f, "oak", dim(shell_, 0.95), 1.15, 0.0008)
        # The fifth place
        with at(p, (-0.060, 0.275, up), 200):
            beaker(p, srgb("#3a5a78", "glaze"))
        with at(p, (-0.060, 0.3525, up), 180):
            flush(p)
        lay_sixth(a)
    seats(a)


def lay_sixth(a: Asset) -> None:
    """Not there at first. Whoever comes back to this room finds that he has been dealt in: five cards at the empty place, squared, and a white button put down for him."""
    p = a.near
    x, y, z = 0.300, 0.235, BOARD_Z + 0.0022
    with at(p, (x, y, z), 38):
        for k in range(5):
            lying_card(p, 0.0012 * math.sin(k * 2.0), 0.0012 * math.cos(k * 3.1), 0.0005 * k, 1.2 * math.sin(k * 1.7))
        with at(p, (-0.052, 0.006, 0.0)):
            turned(p, [(0.0098, 0.0), (0.0108, 0.0010), (0.0100, 0.0028), (0.0076, 0.0022), (0.0003, 0.0021)], "plastic", 16, tint=(0.95, 0.93, 0.88, 0))
            for e in (-1, 1):
                disc(p, (e * 0.0026, 0, 0.00235), 0.0012, "plastic", (0.05, 0.05, 0.05, 0), 6)
    c = p.world((x, y, z))
    lo, hi = c - (0.0665, 0.0665, 0.0009), c + (0.0665, 0.0665, 0.012)
    x0, y0, x1, y1 = X0, Y0, G, Y1
    a.deed("dealt", (x0, y0, x1, y1), on="leave")
    a.piece("hand", tuple(lo), tuple(hi), "comes", when="dealt")


def beaker(p: Mesh, tint: Tint) -> None:
    """A mug, coffee gone cold in it; its ear toward +x."""
    r, h = 0.0405, 0.094
    turned(p, [(r * 0.76, 0.0), (r * 0.94, 0.006), (r, 0.018), (r, h - 0.006), (r * 0.985, h), (r * 0.93, h), (r * 0.89, h * 0.62)], "glaze", 24, tint=tint)
    turned(p, [(r * 0.892, h * 0.62), (0.0004, h * 0.62)], "glaze", 24, tint=srgb("#2a160c", "glaze"))
    way = bend([(r * 0.94, 0, h * 0.80), (r * 1.40, 0, h * 0.84), (r * 1.74, 0, h * 0.60), (r * 1.54, 0, h * 0.32), (r * 0.95, 0, h * 0.22)], 3)
    p.tube(way, 0.0054, "glaze", 8, tint, caps=False)


def folding(p: Mesh, tint: Tint) -> None:
    """A folding chair of the church hall's, as the couple has them: pressed steel and pipe, enamel worn at its edges. Front toward -y, seat at 0.445."""
    for s in (-1, 1):
        x = s * 0.205
        p.tube(bend([(x, -0.235, 0.012), (x, 0.02, 0.50), (x, 0.13, 0.72), (x * 0.985, 0.158, 0.80)], 2), 0.0108, "metal", 9, tint)
        p.tube([(x * 0.9, 0.235, 0.012), (x * 0.9, 0.055, 0.235), (x * 0.9, -0.09, 0.415)], 0.0108, "metal", 9, tint, caps=False)
        for q, y in ((x, -0.235), (x * 0.9, 0.235)):
            turned(p, [(0.0150, 0), (0.0145, 0.026), (0.0112, 0.031)], "rubber", 11, (q, y, 0))
        with at(p, (x + s * 0.0105, 0.012, 0.485), roll=90 * s):  # what it turns on
            turned(p, [(0.0085, 0), (0.0070, 0.0035), (0.0005, 0.005)], "metal", 9, tint=IRON)
    for x, y, z in ((0.2, -0.165, 0.147), (0.185, 0.16, 0.105)):
        p.tube([(-x, y, z), (x, y, z)], 0.0080, "metal", 8, tint, caps=False)
    rim = lambda g, z: raise_(oblong(-0.192 + g, -0.205 + g, 0.192 - g, 0.185 - g, max(0.05 - g, 0.012), 4), z)
    loops(p, [rim(0.004, 0.425), rim(0.0, 0.438), rim(0.007, 0.4455), rim(0.030, 0.4440), rim(0.055, 0.4350), rim(0.11, 0.4330)], "enamel", tint, cap=True)
    p.poly(rim(0.004, 0.425)[::-1], "enamel", dim(tint, 0.6))
    n = 10  # the back: a panel bowed to the shoulders, its two long edges rolled round a wire
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), (0.0, 0.5, 1.0))
    back = np.stack([u * 0.197, 0.128 + 0.030 * v + 0.026 * (1 - u**2), 0.615 + 0.185 * v], -1)
    for off, turn in ((-0.0035, 1), (0.0035, -1)):
        f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)[::turn] for j in range(2) for i in range(n)]
        p.add((back + (0, off, 0)).reshape(-1, 3), f, "enamel", tint, smooth=True)
    for j in (0, 2):
        p.tube(back[j], 0.0068, "enamel", 5, tint)


def seats(a: Asset) -> None:
    """Whatever was at hand, pushed back as five people get up at once."""
    p = a.near
    with at(p, (-7.72, 5.12, 0), 194):  # the grandfather's, a leg of it mended by the nurse
        folding(p, srgb("#7a6a4a", "enamel"))
        a.solid_box(-0.20, -0.20, 0.20, 0.20, 0.8)
        a_, b_ = np.array((-0.205, -0.193, 0.102)), np.array((-0.205, -0.146, 0.190))
        t = np.linspace(0, 1, 7)
        p.tube(a_ + np.outer(t, b_ - a_), [0.0122 + 0.0009 * (i % 2) for i in range(7)], "cloth_plain", 11, srgb("#dcd6c8", "cloth_plain"))
        with at(p, (0.095, 0.133, 0.812)):
            cane(p)
    with at(p, (-8.18, 7.06, 0), 14):  # the fifth: one has to come round to it
        folding(p, srgb("#4c5a50", "enamel"))
        a.solid_box(-0.20, -0.20, 0.20, 0.20, 0.8)
    with at(p, (-8.52, 5.13, 0), 20):  # a bucket, upside down, a cushion on it
        turned(p, [(0.154, 0.0), (0.153, 0.009), (0.146, 0.012), (0.139, 0.085), (0.142, 0.090), (0.138, 0.095), (0.112, 0.294)], "metal", 32, tint=ZINC)
        for s in (-1, 1):
            p.box((s * 0.149 - 0.008, -0.013, 0.022), (s * 0.149 + 0.008, 0.013, 0.048), "metal", dim(ZINC, 0.8), skip="b")
        t = np.linspace(0, math.pi, 13)
        p.tube(np.c_[0.158 * np.cos(t), -0.168 * np.sin(t), 0.035 - 0.028 * np.sin(t)], 0.0024, "metal", 4, IRON, caps=False)
        first = len(p.faces)
        turned(p, [(0.100, 0.293), (0.158, 0.304), (0.172, 0.324), (0.162, 0.346), (0.115, 0.359), (0.040, 0.348), (0.0004, 0.344)], "plaid", 30)
        flat_on(p, first)
        a.solid_circle((0, 0), 0.15, 0.45)
    with at(p, (-9.00, 5.93, 0), 250):  # five gallons of the white the street signs get
        r, h = 0.146, 0.365
        turned(p, [(r, 0.0), (r, 0.244), (r + 0.004, 0.249), (r, 0.254), (r, h - 0.022), (r + 0.007, h - 0.020), (r + 0.007, h - 0.002), (r - 0.012, h - 0.006)], "enamel", 32, tint=srgb("#8f9698", "enamel"))
        turned(p, [(r + 0.0006, 0.140), (r + 0.0006, 0.235)], "paper", 32, tint=srgb("#cbbf9e", "paper"))
        with at(p, (0, 0, h - 0.0065), 24):
            for k in range(2):  # a towel, folded
                soft(p, (-0.105 + 0.004 * k, -0.090, 0.0145 * k), (0.105, 0.088 - 0.004 * k, 0.0145 * k + 0.0142), 0.0065, "cloth_plain", srgb(("#7a3028", "#8c3a30")[k], "cloth_plain"), "b", once=True)
        a.solid_circle((0, 0), 0.14, 0.45)
    with at(p, (-7.18, 6.16, 0), 97):  # a crate of his, on its end
        first, wood = len(p.faces), srgb("#a88858", "wood_raw")
        w, d, h = 0.165, 0.150, 0.455
        for z in (0.0, h - 0.018):
            p.box((-w, -d, z), (w, d, z + 0.018), "wood_raw", dim(wood, 0.95))
        for s in (-1, 1):
            for k in range(3):
                y = -d + 0.006 + k * 0.101
                p.box((s * w - (0.009 if s > 0 else 0), y, 0.002), (s * w + (0 if s > 0 else 0.009), y + 0.086, h - 0.002), "wood_raw", dim(wood, 0.85 + 0.08 * ((k + s) % 3)))
        for k in range(3):
            x = -w + 0.012 + k * 0.106
            p.box((x, d - 0.009, 0.002), (x + 0.090, d, h - 0.002), "wood_raw", dim(wood, 0.88 + 0.06 * k))
        grained(p, first)
        a.solid_box(-w, -d, w, d, 0.46)


def flat_on(p: Mesh, first: int) -> None:
    """Lays the stuff of what was turned since `first` over it from above, as cloth is cut, and not round and round."""
    every = np.vstack(p.verts)
    m = np.linalg.inv(p.frames[-1])
    for i in range(first, len(p.faces)):
        p.uvs[i] = (every[list(p.faces[i])] @ m[:3, :3].T + m[:3, 3])[:, :2]


# --- Along the house's wall
BENCH = (4.40, 5.50)


def bench(a: Asset) -> None:
    """The end of a bench: the vise, tins, a carton of bulbs for next year, and the gun that presses letters into tape, a label still coming out of it."""
    p = a.near
    mid, half, d, top = sum(BENCH) / 2, (BENCH[1] - BENCH[0]) / 2, 0.52, 0.880
    with on(p, "E", G, mid):
        first, wood = len(p.faces), (0.44, 0.44, 0.45, 0.08)
        for k in range(3):
            y = -d + k * d / 3
            p.bevel_box((-half, y + 0.0015, top - 0.045), (half, y + d / 3 - 0.0015, top), 0.004, "oak", dim(wood, 1 + 0.08 * math.sin(k * 4)))
        for x in (-half + 0.06, half - 0.06):
            for y in (-d + 0.05, -0.05):
                p.box((x - 0.044, y - 0.044, 0), (x + 0.044, y + 0.044, top - 0.045), "oak", dim(wood, 0.85), skip="bt")
        p.box((-half + 0.1, -d + 0.030, top - 0.135), (half - 0.1, -d + 0.052, top - 0.045), "oak", dim(wood, 0.8), skip="lrt")
        p.box((-half + 0.03, -d + 0.03, 0.20), (half - 0.03, -0.02, 0.222), "oak", dim(wood, 0.75), skip="k")
        grained(p, first)
        a.solid_box(-half, -d, half, 0, top)
        vise(p, half - 0.17, -d + 0.105, top)
        for x, r, h, lid in ((-0.36, 0.084, 0.19, "#d8c8a0"), (0.20, 0.070, 0.15, "#7a1c1c")):  # paint, a run of each colour down its side
            with at(p, (x, -0.24, 0.2225), 100 * x):
                turned(p, [(r, 0.0), (r, h - 0.006), (r + 0.0025, h - 0.001), (r - 0.010, h - 0.006), (0.0004, h - 0.006)], "metal", 20, tint=dim(ZINC, 0.9))
                turned(p, [(r + 0.0006, 0.03), (r + 0.0006, h - 0.03)], "paper", 20, tint=ink("#b9ac8c"))
                g = np.array((-0.16, 0.16, 0.10, 0.02, -0.06)) - math.pi / 2
                p.poly([((r + 0.0022) * math.cos(q), (r + 0.0022) * math.sin(q), s) for q, s in zip(g, (h - 0.004, h - 0.004, 0.09, 0.05, 0.08), strict=True)][::-1], "enamel", srgb(lid, "enamel"))
        with at(p, (-0.36, -0.14, top + 0.0004), 5):  # last year's bulbs in their carton
            carton(p, 0.26, 0.17, 0.085, ink("#b3a27c"), 0.055)
            for i in range(4):
                g = np.random.default_rng(i)
                c = (-0.085 + 0.055 * (i % 4), -0.03 + 0.06 * (i // 4), 0.047 + 0.004 * (i % 2))
                spare(a, c, float(g.uniform(0, 360)), ("red", "blue", "green", "amber")[i % 4])
        for i, (x, y, g) in enumerate(((-0.17, -0.31, 40), (-0.225, -0.36, 160))):
            spare(a, (x, y, top + 0.0147), g, ("orange", "green")[i])
        with at(p, (0.06, -0.33, top + 0.0004), 158):
            gun(p)
        with at(p, (0.245, -0.095, top + 0.0004)):  # a jar of screws
            p.clear([(0.0004, 0.0), (0.036, 0.0), (0.038, 0.004), (0.038, 0.080), (0.031, 0.092)], 16)
            turned(p, [(0.034, 0.004), (0.035, 0.044), (0.0004, 0.050)], "metal", 14, tint=srgb("#8a7a58", "metal"))
            turned(p, [(0.033, 0.092), (0.0335, 0.105), (0.031, 0.107), (0.0004, 0.107)], "enamel", 18, tint=srgb("#a8342a", "enamel"))


def spare(a: Asset, where: Sequence[float], turn: float, hue: str) -> None:
    """A bulb out of its socket, lying: painted glass, a brass thread."""
    p = a.near
    with at(p, tuple(where), turn, pitch=93):
        turned(p, [(0.0004, -0.0225), (0.0050, -0.0190), (0.0066, -0.0165), (0.0070, 0.0015)], "chrome", 8, tint=BRASS)
        a.bulb("c9", hue, (0, 0, 0), (0, 0, 1), string=219, dead=True)


def vise(p: Mesh, x: float, y: float, z: float) -> None:
    body = srgb("#3e5a68", "metal")
    with at(p, (x, y, z)):
        p.bevel_box((-0.066, -0.010, 0), (0.066, 0.150, 0.018), 0.005, "metal", body)
        soft(p, (-0.042, 0.010, 0.016), (0.042, 0.125, 0.085), 0.012, "metal", body, "b", once=True)
        p.bevel_box((-0.056, -0.014, 0.068), (0.056, 0.024, 0.112), 0.006, "metal", body)
        p.bevel_box((-0.056, -0.080, 0.045), (0.056, -0.044, 0.112), 0.008, "metal", body)
        for y0, y1 in ((-0.044, -0.039), (-0.019, -0.014)):
            p.box((-0.054, y0, 0.088), (0.054, y1, 0.1135), "chrome", dim(STEEL, 0.8), skip="b")
        p.tube([(0, -0.130, 0.062), (0, 0.02, 0.062)], 0.0125, "chrome", 12, STEEL)
        with at(p, (0, -0.130, 0.062), pitch=90):
            turned(p, [(0.0175, -0.002), (0.0175, 0.022), (0.0004, 0.025)], "metal", 14, tint=STEEL)
        p.tube([(-0.035, -0.143, 0.078), (0.085, -0.143, 0.046)], 0.0052, "chrome", 8, STEEL)
        for e in ((-0.035, 0.078), (0.085, 0.046)):
            ball(p, (e[0], -0.143, e[1]), 0.0085, "chrome", STEEL, 9, 5)


def gun(p: Mesh) -> None:
    """The engineer's: a wheel of letters on a pistol grip. He has just made one more."""
    blue = srgb("#2b5a86", "plastic")
    with at(p, (0, 0, 0.0)):
        turned(p, [(0.0360, 0.0135), (0.0400, 0.0150), (0.0400, 0.0270), (0.0360, 0.0285), (0.0004, 0.0285)], "plastic", 26, tint=BLACK)
        for k in range(16):
            g = 2 * math.pi * k / 16
            c, s = math.cos(g), math.sin(g)
            p.poly([(0.034 * c - 0.0016 * s, 0.034 * s + 0.0016 * c, 0.0288), (0.034 * c + 0.0016 * s, 0.034 * s - 0.0016 * c, 0.0288), (0.038 * c + 0.0016 * s, 0.038 * s - 0.0016 * c, 0.0288), (0.038 * c - 0.0016 * s, 0.038 * s + 0.0016 * c, 0.0288)], "plastic", (0.95, 0.95, 0.92, 0))
        for y0, y1, z0, z1, h in ((-0.018, 0.018, 0.0, 0.0133, 0.075), (-0.016, 0.016, 0.0288, 0.0350, 0.052)):
            p.bevel_box((-0.030, y0, z0), (h, y1, z1), 0.004, "plastic", blue)
        p.bevel_box((0.040, -0.018, 0.0005), (0.075, 0.018, 0.034), 0.006, "plastic", blue)
        for a_, b_, dye in (((0.055, 0.010, 0.016), (0.150, 0.052, 0.016), blue), ((0.050, -0.012, 0.016), (0.145, -0.040, 0.016), dim(blue, 0.8))):
            p.tube([a_, tuple((np.array(a_) + b_) / 2 + (0.004, 0.004, 0)), b_], [0.0110, 0.0125, 0.0115], "plastic", 9, dye)
        t = np.linspace(0, 1, 9)  # the tape, curling as it comes
        q = np.c_[-0.030 - 0.085 * t, 0.012 * np.sin(t * 3.2), 0.0215 + 0 * t]
        q[:, 2] = 0.0215 - 0.0095 * t
        v = np.vstack([q + (0, 0, -0.0045), q + (0, 0, 0.0045)])
        both_sides(p, v, [(i, i + 1, 10 + i, 9 + i) for i in range(8)], "plastic", srgb("#7a1518", "plastic"), 0.9, 0.0006)


def tyres(a: Asset) -> None:
    """The summer ones, four, waiting for April in the corner."""
    p = a.near
    r, w = 0.305, 0.185
    for k in range(4):
        with at(p, (-6.945 + 0.008 * math.sin(k * 3), 7.285 + 0.008 * math.cos(k * 2), 0.0006 + (w + 0.0004) * k), 25 * k):
            side = [(r * 0.86, 0.004), (r * 0.965, 0.016), (r, 0.032), (r, 0.062), (r - 0.007, 0.064), (r - 0.007, 0.071), (r, 0.073), (r, w - 0.073), (r - 0.007, w - 0.071), (r - 0.007, w - 0.064), (r, w - 0.062), (r, w - 0.032), (r * 0.965, w - 0.016), (r * 0.86, w - 0.004)]
            turned(p, [side[0], side[1], side[2], side[3], side[6], side[7], side[10], side[11], side[13]] if k == 3 else [side[1], side[2], side[11], side[12]], "rubber", 36 if k == 3 else 32, tint=(0.62, 0.62, 0.62, 0.3))
            if k == 3:
                turned(p, [(r * 0.86, w - 0.004), (r * 0.70, w - 0.009), (r * 0.645, w - 0.026), (r * 0.70, w - 0.060), (r * 0.80, w * 0.5)], "rubber", 38, tint=(0.55, 0.55, 0.55, 0.3))
                t = np.linspace(0, 2 * math.pi, 39)
                p.add(np.vstack([np.c_[q * np.cos(t), q * np.sin(t), np.full(39, w - 0.0064)] for q in (r * 0.835, r * 0.80)]), [(i, i + 1, 40 + i, 39 + i)[::-1] for i in range(38)], "rubber", (1.0, 1.0, 1.0, 0))
    a.solid_circle((-6.945, 7.285), r, 0.75)


def garage(a: Asset) -> None:
    p = a.near
    with at(p, (0, 0, DROP)):
        timber(p)
        strings(a)
        switches(a)
        rug(p)
        drums(a)
        microphone(p)
        amplifier(a)
        guitar(p)
        hideout(a)
        tools(p)
        bar(a)
        footlight(a)
        milkman(p)
        card_table(a)
        bench(a)
        tyres(a)
