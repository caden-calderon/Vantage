"""The hall: a hundred frames, the same children older from one to the next; what hangs by the door; the niche the telephone left; sheets for two beds upstairs. World axes of the plan, floor at 0.
It is 0.89 m wide: on the floor nothing is deeper than 0.10."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from gbedroom import BRASS, SILVER, WOOD
from gcloth import hung_up
from gplan import FACE, FOOT, HEAD, RIGHT, SHUT, WELL, Y0
from gsewing import bolt
from gstairs import GRIP, POST, RISE, slope
from kit import Asset, Mesh, Tint, srgb
from living import woven
from prints import MOULDING, SNAPS, corners, hang, material, moulding, where
from rooms import boot
from small import blob, cable, flatly, ink, pencil, spill, write
from things import at, ball, dim, level, puff, quad
from trees import spray
from walls import on

ROOM = "hall"
INK = srgb("#1a1614", "paint")
GILT = srgb("#927642", "metal")
"""Duller than in the bedroom: nobody polishes a hundred frames."""
THIN = ((0.0, 0.0), (0.12, 1.0), (0.75, 0.9), (1.0, 0.3))
"""A small frame's profile: enough at arm's length."""

# --- What hangs where, by name in prints.SNAPS. No photograph is in this house twice: the living room, the kitchen and her bedroom have the others of ALBUMS["grandmother"]. A dot: the frame that is gone.
Line = tuple[float, float, str]
"""Height of its middle, how tall its frames are, more or less, and what hangs in it from left to right."""
FIRST: tuple[Line, ...] = ((1.9, 0.2, "greatgrandpa greatgran"), (1.685, 0.17, "farm christening"), (1.475, 0.175, "doll schoolhouse"), (1.27, 0.165, "sisters confirmation"))
"""Beside the round glass: before she was married."""
THEN: tuple[Line, ...] = ((1.92, 0.19, "brother carol17"), (1.715, 0.165, "runningboard"), (1.505, 0.185, "baby_robert baby_james"), (1.3, 0.165, "workers"), (1.11, 0.15, "baby_carol robert7"))
FOUR: tuple[Line, ...] = ((1.92, 0.19, "anna4 anna6 anna8 anna10 anna13 anna15"), (1.70, 0.185, "mark5 mark7 mark8 mark10 mark12 mark14"), (1.48, 0.19, "susan4 susan5 susan8 susan10 susan12 susan15"), (1.26, 0.185, "david4 david6 david9 . david13 david15"))
"""The four, a line to each, from small to nearly grown; at seventeen they stand on the television."""
LATE: tuple[Line, ...] = ((1.83, 0.215, "robert12 graduation wedding70s bridesmaids"), (1.575, 0.2, "james7 james11 prom newborn birthday"), (1.335, 0.175, "carol6 carol11 garden college baseball band"))
"""The back hall: her three at school, and what came of it."""
CLIMB: tuple[Line, ...] = ((1.17, 0.2, "pumpkins fish gocart sled halloween tinsel sedan"), (1.55, 0.215, "sprinkler soccer canyon thanksgiving workshop"))
"""Up the stairs, seen from their foot, the lowest at the right: heights over the noses of the steps."""


def picture(p: Mesh, name: str, w: float, h: float, y: float, tint: Tint) -> None:
    """prints.hang, as faded as it is."""
    first = len(p.faces)
    hang(p, "snaps", name, w, h, y)
    p.tints[first] = np.tile(np.asarray(tint, float), (4, 1))


KINDS: tuple[tuple[str, Tint, float, float, tuple], ...] = (
    # material, tint, how wide, how thick, profile
    ("walnut", dim(WOOD, 1.1), 0.016, 0.014, THIN), ("metal", GILT, 0.009, 0.012, THIN), ("oak", (0.4, 0.38, 0.38, 0), 0.018, 0.013, THIN), ("chrome", SILVER, 0.008, 0.011, THIN), ("walnut", dim(WOOD, 0.6), 0.022, 0.018, MOULDING[1:]),
    ("paint", INK, 0.011, 0.013, THIN), ("metal", dim(GILT, 0.8), 0.022, 0.018, MOULDING[1:]), ("trim", (0.44, 0.42, 0.37, 0), 0.014, 0.012, THIN),
)


def frame(p: Mesh, name: str, w: float, h: float, kind: int, mount: float, tint: Tint) -> None:
    """At y 0, its middle at the origin. The card between frame and picture is one flat piece."""
    mat, dye, b, t, prof = KINDS[kind]
    moulding(p, w, h, b, t, mat, dye, prof)
    a, c = w - 2 * b, h - 2 * b
    if mount:
        v = np.vstack([corners(a, c, -t * 0.3), corners(a - 2 * mount, c - 2 * mount, -t * 0.3)])
        p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "trim", srgb("#d0c5aa", "trim"))
        a, c = a - 2 * mount, c - 2 * mount
    picture(p, name, a, c, -t * 0.3, tint)


def oval(p: Mesh, name: str, w: float, h: float, tint: Tint) -> None:
    """Pressed brass round a bulging glass, as brides were hung."""
    n = 24
    t = np.arange(n) / n * 2 * math.pi
    o = np.c_[np.cos(t), np.sin(t)] * [w / 2, h / 2]
    ring = lambda k, y: np.c_[o[:, 0] * k, np.full(n, y), o[:, 1] * k]
    p.add(np.vstack([ring(1, 0), ring(0.96, -0.013), ring(0.86, -0.009), ring(0.83, -0.004)]), [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(3) for i in range(n)], "metal", dim(GILT, 0.85), smooth=True)
    u0, v0, u1, v1 = where("snaps", name, w * 0.84, h * 0.84)
    s = np.c_[np.cos(t), np.sin(t)] * 0.5 + 0.5
    p.add(ring(0.84, -0.0045), [range(n)], material("snaps", name), tint, np.c_[u0 + s[:, 0] * (u1 - u0), v0 + s[:, 1] * (v1 - v0)])


def fade(rng: np.random.Generator, old: float = 0.0) -> Tint:
    """Fifteen summers of light from the front door: paler, and warmer."""
    k = rng.uniform(0.46, 0.56)
    warm = rng.uniform(0, 0.07) + old
    return (k * (1 + warm * 0.6), k, k * (1 - warm), 0.0)


def lines(p: Mesh, place: Callable, left: float, right: float, rows: Sequence[Line], rng: np.random.Generator, lift: Callable[[float], float] = lambda _: 0.0, slant: float = 0.0) -> list[tuple[float, float]]:
    """Hung line by line, by eye: what room is left over is shared out between the frames, nearly evenly. place(x, z, lean) is a frame on the wall; lift: how much higher the line runs at x, slant: how much each metre. Gives where frames are
    missing."""
    gone = []
    for z0, tall, names in rows:
        made = []
        for name in names.split():
            aspect = SNAPS[name].aspect if name != "." else 0.8
            kind = int(rng.integers(len(KINDS)))
            h = tall * float(rng.uniform(0.92, 1.07)) * (0.93 if aspect > 1 else 1)
            mount = float(rng.uniform(0.012, 0.018)) if h > 0.17 and rng.random() < 0.55 else 0.0
            round_ = name in OVAL
            rim = 2 * (KINDS[kind][2] + mount)
            made.append((name, h * 0.78 if round_ else (h - rim) * aspect + rim, h, kind, mount))
        spare = right - left - sum(q[1] for q in made)
        assert spare > 0.012 * (len(made) - 1), (names, spare)
        gap = min(spare / max(1, len(made) - 1), 0.16)
        x = left + (spare - gap * (len(made) - 1)) / 2
        for name, w, h, kind, mount in made:
            c = x + w / 2 + float(rng.uniform(-0.12, 0.12)) * min(gap, 0.05)
            z = z0 + float(rng.normal(0, 0.005)) + lift(c)
            x += w + gap
            if name == ".":
                gone.append((c, z))
                continue
            with place(c, z, float(np.clip(rng.normal(0, 0.7), -1.8, 1.8))):
                old = 0.06 if SNAPS[name].sheet == "snaps2" else 0
                oval(p, name, w, h, fade(rng, old)) if name in OVAL else frame(p, name, w, h, kind, mount, fade(rng, old))
            p.__dict__["frames_hung"] = p.__dict__.get("frames_hung", 0) + 1
    return gone


OVAL = ("greatgrandpa", "greatgran", "wedding70s")


def hundred(p: Mesh) -> None:
    """Seventy years of photographers, the last thirty of them at the school. A hand's breadth free along rail, corners and doors."""
    rng = np.random.default_rng(1911)
    left = lambda x, z, lean: on(p, "W", -0.85, x, z, roll=lean)
    lines(p, left, 2.4, 2.84, FIRST, rng)
    lines(p, left, 3.4, 3.79, THEN, rng)
    # The passage's right wall. One frame is gone out of David's line: the paper under it has kept its colour
    here = lambda x, z, lean: on(p, "E", FACE, 4.45 - x, z, roll=lean)
    for x, z in lines(p, here, 0.08, 1.3, FOUR, rng):
        with here(x, z, 0.7):
            a, c = 0.068, 0.085
            quad(p, -a, -c, a, c, "wallpaper_small", (0.68, 0.65, 0.62, 0), -0.0007)
            for x0, z0, x1, z1 in ((-a - 0.003, -c - 0.003, a + 0.003, -c), (-a - 0.003, c, a + 0.003, c + 0.004), (-a - 0.003, -c, -a, c), (a, -c, a + 0.003, c)):  # forty years of dust round its edge
                quad(p, x0, z0, x1, z1, "wallpaper_small", (0.33, 0.29, 0.24, 0), -0.0008)
            p.tube([(0.004, 0, c - 0.03), (0.004, -0.014, c - 0.026)], 0.0014, "metal", 5)
    # Up the stairs over the rail; the upper line begins beyond the picture rail that turns up at the ceiling's edge
    y1 = HEAD - 0.09
    up = lambda x: slope(y1 - x)
    stair = lambda x, z, lean: on(p, "E", RIGHT, y1 - x, z, roll=lean)
    lines(p, stair, 0.0, y1 - 1.5, CLIMB[:1], rng, up)
    lines(p, stair, 0.0, y1 - WELL - 0.11, CLIMB[1:], rng, up)
    # The back hall
    lines(p, lambda x, z, lean: on(p, "N", x, 4.82, z, roll=lean), -2.42, -0.95, LATE, rng)


# --- By the door
def hat(p: Mesh) -> None:
    """His. Grey felt, a darker band with its flat bow, creased along the crown and pinched where he took hold of it. It hangs by its brim, the crown to the room: its own axis points to -y, its front is up."""
    n = 32
    t = np.arange(n + 1) / n * 2 * math.pi
    felt, band = srgb("#6e675c", "cloth_plain"), srgb("#2e2a28", "cloth_plain")
    side, up = np.cos(t), np.sin(t)
    fore = np.clip(up, 0, 1)

    def ring(a: float, b: float, y: float | np.ndarray, pinch: float = 0.0) -> np.ndarray:
        k = 1 - pinch * fore**2 * np.abs(side) ** 0.5 * 1.6
        return np.c_[a * side * k, np.zeros(n + 1) - y, b * up]
    curl = 0.017 * np.abs(side) ** 3 - 0.012 * fore**3  # the brim: up at the sides, snapped down in front
    part = [ring(0.138, 0.157, 0.012 + curl), ring(0.143, 0.162, 0.0145 + curl), ring(0.141, 0.16, 0.0185 + curl), ring(0.118, 0.137, 0.017 + curl * 0.45), ring(0.093, 0.114, 0.0165), ring(0.085, 0.106, 0.022), ring(0.0835, 0.104, 0.047), ring(0.0815, 0.102, 0.05), ring(0.077, 0.097, 0.082, 0.1), ring(0.07, 0.09, 0.106, 0.2),
            ring(0.058, 0.078, 0.117, 0.24), ring(0.04, 0.062, 0.113, 0.2), ring(0.016, 0.045, 0.101), ring(0.0005, 0.036, 0.099)]
    m = n + 1
    v = np.vstack(part)
    for j in range(len(part) - 1):
        p.add(v[j * m : (j + 2) * m], [(i, i + 1, m + i + 1, m + i) for i in range(n)], "cloth_plain", band if j == 5 else dim(felt, 0.8 if j in (4, 12) else 1.0), smooth=True)
    p.add(np.vstack([ring(0.138, 0.157, 0.012 + curl), ring(0.09, 0.11, 0.011)]), [(i, m + i, m + i + 1, i + 1) for i in range(n)], "cloth_plain", dim(felt, 0.6), smooth=True)  # under the brim
    with at(p, (-0.0855, -0.035, 0.0), roll=0, yaw=-80):
        p.bevel_box((-0.013, -0.004, -0.02), (0.013, 0.003, 0.02), 0.003, "cloth_plain", band)
        p.bevel_box((-0.0145, -0.006, -0.005), (0.0145, 0.003, 0.005), 0.002, "cloth_plain", dim(band, 1.3))


def umbrellas(p: Mesh) -> None:
    """A stand of pressed brass, flat as an envelope, from when the hall was built; one black umbrella, one stick."""
    w, d, h = 0.085, 0.092, 0.46
    q = [(w * math.cos(t), -d / 2 + d / 2 * math.sin(t)) for t in np.arange(12) / 12 * 2 * math.pi]
    rows_ = [(0.0, 0.94), (0.02, 1.0), (h - 0.02, 0.98), (h, 1.04)]
    v = np.array([(x * k, -d / 2 + (y + d / 2) * k, z) for z, k in rows_ for x, y in q])
    p.add(v, [(j * 12 + i, j * 12 + (i + 1) % 12, j * 12 + 12 + (i + 1) % 12, j * 12 + 12 + i) for j in range(3) for i in range(12)], "metal", dim(BRASS, 0.95), smooth=True)
    p.add(v[24:], [(i, 12 + i, 12 + (i + 1) % 12, (i + 1) % 12) for i in range(12)], "metal", dim(GILT, 0.3))
    p.poly([(x * 0.97, -d / 2 + (y + d / 2) * 0.97, h - 0.12) for x, y in q], "rubber")
    dark = srgb("#1d2024", "cloth_plain")
    p.tube([(-0.02, -0.05, 0.2), (-0.035, -0.045, 0.45), (-0.045, -0.04, 0.6)], [0.018, 0.024, 0.012], "cloth_plain", 8, dark, caps=False)
    hook = [(-0.045, -0.04, 0.59), (-0.05, -0.038, 0.68), (-0.05, -0.038, 0.725), (-0.034, -0.038, 0.752), (-0.012, -0.038, 0.748), (-0.002, -0.038, 0.722)]
    p.tube(hook, 0.0085, "walnut", 7, dim(WOOD, 0.9))
    cane = [(0.04, -0.04, 0.2), (0.03, -0.045, 0.66), (0.028, -0.046, 0.78), (0.014, -0.05, 0.815), (-0.014, -0.056, 0.812), (-0.026, -0.058, 0.78)]
    p.tube(cane, 0.0095, "oak", 7, (0.4, 0.36, 0.34, 0))


def by_the_door(a: Asset) -> None:
    p = a.near
    plum = srgb("#5e3f4c", "cloth_plain")
    with on(p, "S", 0.70, Y0, 1.52), at(p, (0.0, -0.046, 0.022)):  # on the middle one of three hooks, its loop over the brass
        if True:
            front = hung_up(p, 1.02, 0.146, 0.2, "cloth_plain", plum, seed=6, nu=22, nv=16, deep=0.05, lapel=(0.3, 0.056), facing=dim(plum, 1.1), lining=srgb("#6a5a58", "cloth_plain"), buttons=(0.36, 0.5, 0.64), arm=0.53, r=0.05)
            for g in (-1, 1):  # pockets with a flap, a tissue in one
                c = [front(g * x, z, 0.0125) for x, z in ((0.05, -0.665), (0.125, -0.655), (0.125, -0.605), (0.05, -0.612))]
                e = [front(g * x, z, 0.002) for x, z in ((0.047, -0.668), (0.128, -0.658), (0.128, -0.6), (0.047, -0.607))]
                p.poly(c[::g], "cloth_plain", dim(plum, 0.96))
                p.add(np.array([*e, *c]), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i)[::g] for i in range(4)], "cloth_plain", dim(plum, 0.6))
            c = front(-0.07, -0.21, 0.022)  # a sprig of holly from the church bazaar
            for q in (-40, 25, 80):
                with at(p, c, roll=q):
                    o = [(0, 0), (0.006, 0.008), (0.009, 0.018), (0.005, 0.026), (0, 0.036), (-0.005, 0.026), (-0.009, 0.018), (-0.006, 0.008)]
                    p.poly([(x, -0.002 * (abs(x) > 0.007), z) for x, z in o], "plastic", srgb("#234a2c", "plastic"))
            for k in range(3):
                ball(p, c + (0.004 * math.cos(k * 2.1), -0.004, 0.004 * math.sin(k * 2.1)), 0.0042, "plastic", srgb("#a01418", "plastic"), 7, 4)
    with on(p, "S", 0.715, Y0, 1.86):  # his hat above it, on a peg of its own
        p.tube([(0, 0, 0.128), (0, -0.05, 0.14), (0, -0.062, 0.15)], 0.007, "oak", 8, (0.4, 0.37, 0.36, 0))
        with at(p, (0, 0, 0), pitch=-7, roll=5):
            hat(p)
    with on(p, "S", 0.62, Y0, 0):  # small rubber boots, yellow once; nobody has a foot for them now
        for x, y, yaw in ((0.02, -0.036, 87), (-0.005, -0.09, 93)):
            with at(p, (x, y - 0.019, 0), yaw, scale=(0.56, 0.62, 0.62)):
                boot(p, srgb("#b08a2c", "plastic"))
    with on(p, "S", 0.858, Y0, 0), at(p, (0, -0.021, 0)):
        umbrellas(p)
    a.solid_box(0.53, Y0, 0.95, Y0 + 0.13)
    # A mat, and the runner that has saved the boards
    with at(p, (0.02, 0.52, 0.0), 1.5):
        p.bevel_box((-0.31, -0.19, 0), (0.31, 0.19, 0.012), 0.005, "wool", srgb("#6e5634", "wool"))
        for x0, y0, x1, y1 in ((-0.28, -0.16, 0.28, -0.145), (-0.28, 0.145, 0.28, 0.16), (-0.28, -0.145, -0.265, 0.145), (0.265, -0.145, 0.28, 0.145)):
            level(p, x0, y0, x1, y1, 0.0124, "wool", srgb("#3a2a1c", "wool"))
    runner(p, -0.4, 1.32, 4.42, 0.56)


def runner(p: Mesh, x: float, y0: float, y1: float, wide: float) -> None:
    """The stairs' own carpet: they bought what was left of the roll. Its middle is trodden pale, one corner never lay flat."""
    wine, gold = srgb("#5c2226", "carpet"), srgb("#a88a58", "carpet")
    xs = np.array([0, 0.045, 0.068, 0.17, 0.39, wide - 0.068, wide - 0.045, wide]) + x - wide / 2
    ys = np.r_[np.linspace(y0, y0 + 0.2, 3), np.linspace(y0 + 0.75, y1 - 0.3, 4), y1]
    n = len(xs)
    lift = lambda i, j: 0.007 + 0.016 * max(0.0, 1 - j / 1.5) * max(0.0, 1 - (n - 1 - i) / 2.5)
    v = np.array([(q + 0.006 * math.sin(y * 2.1), y, lift(i, j)) for j, y in enumerate(ys) for i, q in enumerate(xs)])
    for i in range(n - 1):
        tint = gold if i in (1, 5) else dim(wine, 1.3 if i == 3 else 1.0)
        p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(ys) - 1)], "carpet", tint, v[:, :2], smooth=True)
    edge = [*range(n), *(j * n + n - 1 for j in range(1, len(ys))), *((len(ys) - 1) * n + i for i in range(n - 2, -1, -1)), *(j * n for j in range(len(ys) - 2, 0, -1))]
    m = len(edge)
    q = v[edge]
    p.add(np.vstack([q * (1, 1, 0), q]), [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "carpet", dim(wine, 0.7))


# --- The niche, and the round glass over it
def niche(p: Mesh) -> None:
    """Pad and pencil still wait for the telephone. A rose from some Sunday, long dry."""
    with on(p, "W", -0.85, 3.12, 0.982):
        with at(p, (-0.055, 0.045, 0), -8):
            p.box((-0.04, -0.06, 0), (0.04, 0.06, 0.009), "paper", (0.95, 0.9, 0.78, 0), skip="b")
            p.box((-0.041, 0.05, 0), (0.041, 0.061, 0.0105), "paper", ink("#7a2c28"), skip="b")
            with flatly(p, 0, 0, 0.0094):  # who has rung to say they are on their way: ticked, ticked, ticked
                for k, name in enumerate(("ANNA", "MARK", "SUSAN", "DAVID")):
                    z = 0.03 - 0.021 * k
                    write(p, name, -0.032, z, 0.0095, ink("#34343c"), pen=0.1, wob=0.05, rng=np.random.default_rng(k + 4))
                    if k < 3:
                        p.tube([(0.018, -0.0006, z + 0.004), (0.021, -0.0006, z), (0.029, -0.0006, z + 0.011)], 0.0006, "paper", 3, ink("#34343c"), caps=False)
            pencil(p, 0.052, 0.0, 74, "#b08a28", 0.11, 0.0045)
        cable(p, [(0.012, 0.09, 0.006), (0.034, 0.045, 0.002), (0.02, 0.0, 0.002), (-0.002, -0.004, 0.004)], 0.0009, srgb("#cfc4a4", "cloth_plain"), 3, 3, mat="cloth_plain")
        with at(p, (0.095, 0.075, 0)):  # the bud vase
            p.lathe([(0.021, 0), (0.026, 0.012), (0.024, 0.035), (0.01, 0.075), (0.0085, 0.105), (0.0125, 0.118), (0.0105, 0.117)], "glaze", 12, tint=srgb("#7e9aa8", "glaze"))
            stem = srgb("#4a4630", "paint")
            cable(p, [(0, 0, 0.1), (-0.003, -0.006, 0.18), (-0.012, -0.022, 0.23), (-0.026, -0.045, 0.232), (-0.034, -0.058, 0.212)], 0.0017, stem, 4, 3, mat="paint")
            with at(p, (-0.036, -0.062, 0.203), pitch=30):  # its head, hanging
                for r, h, twist in ((0.013, 0.03, 0.0), (0.009, 0.034, 0.5)):
                    t = np.arange(8) * math.pi / 4 + twist
                    k = np.where(np.arange(8) % 2, 1.12, 0.86)
                    ring = np.vstack([np.c_[0.004 * np.cos(t), 0.004 * np.sin(t), np.zeros(8)], np.c_[r * k * np.cos(t), r * k * np.sin(t), np.full(8, -h * 0.5)], np.c_[r * 0.72 * k * np.cos(t), r * 0.72 * k * np.sin(t), np.full(8, -h) - 0.003 * k]])
                    p.add(ring, [(j * 8 + (i + 1) % 8, j * 8 + i, j * 8 + 8 + i, j * 8 + 8 + (i + 1) % 8) for j in (0, 1) for i in range(8)], "paper", ink("#4e2420") if r > 0.01 else ink("#6e3a2c"), smooth=True)
            for q, z in ((0.6, 0.15), (3.3, 0.19)):
                c = np.array([-0.002, -0.005, z])
                e = c + (0.03 * math.cos(q), 0.012 * math.sin(q) - 0.01, -0.022)
                s = np.array([-math.sin(q) * 0.007, math.cos(q) * 0.007, 0.004])
                p.add(np.array([c, (c + e) / 2 + s, e, (c + e) / 2 - s]), [(0, 1, 2, 3), (3, 2, 1, 0)], "paper", ink("#57502e"))
        for x, y, k in ((0.06, 0.03, 1), (0.03, 0.055, 2)):  # two petals
            spill(p, blob(x, y, 0.006, k, 6), 0.0018, "paper", ink("#5e2a22"))
    with on(p, "W", -0.85, 3.12, 1.77):
        with at(p, pitch=90):
            p.lathe([(0.158, 0), (0.166, 0.012), (0.16, 0.026), (0.143, 0.03), (0.13, 0.02), (0.126, 0.012)], "metal", 24, tint=GILT)
            r = 0.127  # a glass like the back of a spoon: the whole passage in it
            p.lathe([(r * math.sin(q) / math.sin(0.62), 0.012 + (math.cos(q) - math.cos(0.62)) * r / math.sin(0.62) * 0.62) for q in np.linspace(0.62, 0.004, 6)], "chrome", 24, tint=(0.54, 0.54, 0.52, 0))
        for k in range(12):
            q = k * math.pi / 6
            ball(p, (0.1455 * math.cos(q), -0.029, 0.1455 * math.sin(q)), 0.0058, "metal", GILT, 5, 2)
        for s in (-1, 1):  # holly behind it, as every year
            for lean, long in ((28, 0.1), (62, 0.085), (-4, 0.08)):
                with at(p, (s * 0.02, -0.034, 0.152), roll=s * lean):
                    o = [(0, 0), (0.012, 0.012), (0.02, 0.03), (0.013, 0.042), (0.022, 0.06), (0.012, 0.072), (0.0, long), (-0.012, 0.072), (-0.022, 0.06), (-0.013, 0.042), (-0.02, 0.03), (-0.012, 0.012)]
                    v = np.array([(x, -0.004 * (abs(x) > 0.016) - 0.012 * z / long, z) for x, z in o] + [(0, 0.004, long * 0.5)])
                    p.add(v, [(i, (i + 1) % 12, 12) for i in range(12)], "plastic", srgb("#234a2c", "plastic"), smooth=True)
        for x, z in ((-0.012, 0.154), (0.013, 0.158), (0.001, 0.142)):
            ball(p, (x, -0.045, z), 0.0085, "plastic", srgb("#a01418", "plastic"), 7, 4)


def bow(p: Mesh, r: float, seed: int) -> None:
    """Satin, two fingers wide, wound round the rail and tied: two loops one can look through, a knot, two tails that curl. The rail behind it at y 0."""
    red, wide = srgb("#96161a", "cloth_plain"), 0.0165
    rng = np.random.default_rng(seed)

    def strip(way: np.ndarray, across: np.ndarray) -> None:
        n = len(way)
        v = np.vstack([way - across, way + across])
        f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
        nrm = np.cross(np.gradient(way, axis=0), across)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        p.add(v + np.tile(nrm * 0.0016, (2, 1)), f, "cloth_plain", red, smooth=True)
        p.add(v - np.tile(nrm * 0.0016, (2, 1)), [g[::-1] for g in f], "cloth_plain", dim(red, 0.82), smooth=True)
    q = np.linspace(0, 1, 13)
    for s in (-1, 1):
        k, up = float(rng.uniform(0.92, 1.1)), float(rng.uniform(-0.1, 0.15))
        way = np.c_[s * r * 1.05 * k * np.sin(q * math.pi) ** 0.85, -0.022 - 0.02 * np.sin(q * math.pi), r * (0.36 * np.sin(q * 2 * math.pi) * (0.6 + 0.4 * np.sin(q * math.pi)) + (0.1 + up) * np.sin(q * math.pi) - 0.16 * np.sin(q * math.pi) ** 4)]
        half = wide * np.interp(q, [0, 0.22, 0.78, 1], [0.4, 1, 1, 0.4])[:, None]
        strip(way, half * np.array([0.05 * s, 0.93, 0.36]))
        t = np.linspace(0, 1, 9)
        long = r * float(rng.uniform(1.55, 1.95))
        tail = np.c_[s * r * (0.1 + 0.62 * t + 0.09 * np.sin(t * 5)), -0.026 - 0.012 * np.sin(t * 4.5 + s), -long * t * (0.72 + 0.28 * t)]
        turn = 0.5 * np.sin(t * 5 + s)
        strip(tail, wide * np.interp(t, [0, 0.2, 1], [0.4, 1, 1])[:, None] * np.c_[np.cos(turn) * 0.95, np.sin(turn), np.full(9, 0.25 * s)])
    p.bevel_box((-0.0095, -0.035, -0.0115), (0.0095, -0.012, 0.0125), 0.006, "cloth_plain", dim(red, 0.92))


def greens(a: Asset) -> None:
    """Spruce wound along the handrail and tied to it with three red bows. For years there were no bulbs in it, for she does not trust old wires near the paper; this year there is one string, since the stairs must be lit for
    whoever comes late."""
    p = a.near
    rng = np.random.default_rng(24)
    grip = lambda y: np.array([POST - 0.012, y, slope(y) + GRIP])
    y0, y1 = FOOT + 0.05, SHUT - 0.13
    ties = np.linspace(y0 + 0.06, y1 - 0.06, 4)
    n = 31
    for i in range(n):
        y = y0 + (y1 - y0) * (i + 0.5) / n
        gap = float(np.min(np.abs(ties - y))) / ((ties[1] - ties[0]) / 2)
        c = grip(y) + (-0.018, 0, -0.012 - 0.075 * min(1.0, gap) ** 1.4)
        d = np.array([0, 0.75, 0.66]) * (1 if i % 2 else -1)
        for k in range(3):
            way = d + (float(rng.uniform(-0.75, 0.1)), float(rng.uniform(-0.2, 0.2)), (0.6, -0.7, -0.1)[k] + float(rng.uniform(-0.25, 0.25)))
            spray(p, c, way, float(rng.uniform(0.12, 0.165)), dim((0.6, 1.0, 0.64, 0), float(rng.uniform(0.6, 1.15))), c + (-1.0, float(rng.uniform(-0.8, 0.2)), float(rng.uniform(-0.1, 0.6))), "small", 0.12, 0, 1.5, 1, True, flip=k == 1)
    for k, y in enumerate(ties[:3]):
        with at(p, grip(y) + (-0.034, 0, -0.012), -90 + 8 * (k - 1), roll=6 * (k - 1)):
            bow(p, 0.06, k)
    lay = [grip(y) + (-0.03 + 0.016 * math.sin(i * 2.2), 0, 0.012 + 0.02 * math.cos(i * 1.7)) for i, y in enumerate(np.linspace(y0 + 0.02, y1 - 0.04, 12))]
    p.tube(lay, 0.0022, "plastic", 3, srgb("#1c3a22", "plastic"), caps=False)
    for i, c in enumerate(lay[:-1]):
        a.bulb("c7", "white", c + (0.004, 0, 0.012), (0.25 if i % 2 else -0.5, 0.1, 0.85), string=94, clear=True)


# --- Linen, and what is on its way up
def pile(p: Mesh, w: float, d: float, many: Sequence[tuple[str, float]], mat: str = "cloth_plain", seed: int = 0) -> float:
    """Folded, the round edge to the front, no two quite over each other. Gives how high it stands."""
    z = 0.0
    for k, (hue, t) in enumerate(many):
        s = math.sin(k * 2.7 + seed)
        with at(p, (0.005 * s, 0, z), 1.6 * math.sin(k * 4.1 + seed)):
            first = len(p.faces)
            bolt(p, w / 2 * (1 - 0.02 * abs(s)), d, t)
            for i in range(first, len(p.faces)):
                p.mats[i] = mat
                p.tints[i] = np.tile(np.asarray(srgb(hue, mat), float), (len(p.tints[i]), 1))
        z += t * 0.985
    return z


def closet(p: Mesh) -> None:
    """Behind the door that stands ajar: enough for six beds, ironed; at the back of one shelf a parcel that was wrapped in November."""
    white, blue, rose, cream = "#d9d3c4", "#a9b6c0", "#c0a09a", "#cbbf9f"
    for x, z, w, many, mat in ((-1.29, 1.32, 0.34, ((white, 0.034), (white, 0.036), (blue, 0.036), (white, 0.034), (rose, 0.036)), "cloth_plain"), (-1.65, 1.32, 0.32, ((cream, 0.04), (white, 0.036), (white, 0.036)), "cloth_plain"),
                               (-1.28, 0.92, 0.33, ((rose, 0.052), (rose, 0.05), (cream, 0.054), (blue, 0.05)), "wool"), (-1.65, 0.92, 0.3, ((blue, 0.055), (white, 0.05), (cream, 0.052)), "wool"),
                               (-1.3, 0.5, 0.36, (("#7a4a4c", 0.075), ("#5f7080", 0.07)), "wool"), (-1.3, 1.72, 0.34, ((white, 0.05), (cream, 0.055)), "wool")):
        with at(p, (x, 3.42, z), 180):
            pile(p, w, 0.215, many, mat, round(x * 100 + z * 10))
    with at(p, (-1.215, 3.6, 1.32 + 0.174), 172):  # a bag of lavender
        puff(p, (-0.035, -0.025, 0), (0.035, 0.025, 0.026), 0.012, "cloth_plain", srgb("#8f84a8", "cloth_plain"), skip="b")
    with at(p, (-1.655, 3.42, 0.5), 5):
        p.bevel_box((-0.13, -0.1, 0), (0.13, 0.1, 0.12), 0.004, "paper", ink("#8c1a1c"))
        for q in ((-0.012, -0.101, 0.012, 0.101), (-0.131, -0.012, 0.131, 0.012)):
            level(p, *q, 0.1208, "plastic", srgb("#d8c07a", "plastic"))
        quad(p, -0.012, 0, 0.012, 0.12, "plastic", srgb("#d8c07a", "plastic"), -0.1008)


def going_up(p: Mesh) -> None:
    """On the second step, against the wall: towels for two, tied up with a ribbon, a new toothbrush each, small pyjamas ironed flat. She meant to take them when next she went."""
    with at(p, (0.755, FOOT + 1 * 0.235 + 0.117, 2 * RISE + 0.007), 5):
        with at(p, (0, 0.02, 0)):
            top = pile(p, 0.27, 0.105, (("#c9bfa6", 0.042), ("#c9bfa6", 0.04), ("#93a6a0", 0.04), ("#93a6a0", 0.042)), "wool", 3)
        with at(p, (0.004, -0.004, top - 0.002), -3):
            first = len(p.faces)
            with at(p, (0, 0.012, 0)):
                bolt(p, 0.115, 0.085, 0.026)
            for i in range(first, len(p.faces)):  # striped flannel
                p.mats[i], p.uvs[i] = "wallpaper_small", p.uvs[i] * 2.2
                p.tints[i] = np.tile((0.36, 0.44, 0.56, 0.0), (len(p.tints[i]), 1))
        red = srgb("#96181c", "cloth_plain")
        for x in (-0.055,):  # round the lot, a flat bow on top
            v = np.array([(x + s * 0.008, y, z) for y, z in ((-0.0875, 0.0), (-0.0885, top + 0.022), (-0.072, top + 0.0262), (0.07, top + 0.0262)) for s in (-1, 1)])
            p.add(v, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(3)], "cloth_plain", red, smooth=True)
            for s in (-1, 1):
                t = np.linspace(0, 1, 6)
                q = np.c_[x + s * 0.04 * np.sin(t * math.pi) * (1 + 0.2 * t), -0.02 + 0.006 * t, top + 0.0275 + 0.012 * np.sin(t * math.pi) ** 2]
                w = np.c_[0 * t, 0 * t + 0.0075, 0 * t]
                k = len(q)
                vv = np.vstack([q - w, q + w])
                f = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
                p.add(vv, f, "cloth_plain", red, smooth=True)
                p.add(vv - (0, 0, 0.001), [g[::-1] for g in f], "cloth_plain", dim(red, 0.8), smooth=True)
        for y, yaw, hue in ((-0.04, 6, "#a83038"), (-0.018, -4, "#3a6a9a")):  # still in their tubes
            with at(p, (0.05, y, top + 0.031), yaw):
                p.tube([(-0.07, 0, 0), (0.07, 0, 0)], 0.0052, "plastic", 5, srgb(hue, "plastic"))
                p.box((0.035, -0.0045, 0.003), (0.062, 0.0045, 0.0105), "trim", (0.8, 0.78, 0.74, 0), skip="b")


def night_light(a: Asset) -> None:
    """A shell of pink glass in the socket by the floor, four watts: for whoever gets up in the night in a house he does not know."""
    p = a.near
    with on(p, "N", -2.0, 4.82, 0.09), at(p, (-0.022, -0.0245, 0)):
        p.bevel_box((-0.014, -0.026, -0.02), (0.014, 0, 0.022), 0.005, "plastic", srgb("#d8cdb0", "plastic"))
        n = 9
        t = np.linspace(-1.25, 1.25, n)
        out = np.array([(0.052 * math.sin(q), -0.03 - 0.018 * math.cos(q), 0.018 + 0.06 * math.cos(q)) for q in t])
        mid = np.array([(0.03 * math.sin(q), -0.043 - 0.006 * math.cos(q), 0.018 + 0.034 * math.cos(q)) for q in t])
        foot = np.array([(0.008 * math.sin(q), -0.034, 0.012) for q in t])
        v = np.vstack([foot, mid, out])
        rib = np.where(np.arange(n) % 2, 1.12, 0.86)
        e = np.concatenate([1.7 * rib, 2.4 * rib, 0.9 * rib])
        tint = np.c_[np.ones(3 * n), np.repeat((0.5, 0.52, 0.4), n), np.repeat((0.22, 0.25, 0.17), n), e / 8]
        f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in (0, 1) for i in range(n - 1)]
        p.add(v, f, "lit", tint, smooth=True)
        p.add(v + (0, 0.0015, 0), [g[::-1] for g in f], "lit", tint, smooth=True)
        a.lamp("figure", (0, -0.075, 0.05), 0.08, (1, 0.44, 0.15), 0.02, ROOM)


def hall(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    hundred(p)
    by_the_door(a)
    niche(p)
    night_light(a)
    greens(a)
    closet(p)
    going_up(p)
    woven(p, first)
    print("  frames", p.__dict__["frames_hung"], flush=True)

