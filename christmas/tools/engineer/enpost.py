"""What the two of them send each other, and the board on which one sees it go. Hers to him: a star and a folded slip, from the wagon at the kitchen table to his bench. His to her: a small blue packet, from the bench to her empty plate. On the way both ride in the
open wagon (`engineer_star`, `engineer_packet`: assets of their own, entrain.py; src/world/rail.ts), and what sends them is that somebody leaves the room they stand in."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from endeeds import piece
from enline import BED, BRASS, IRON, WOOD, reach, run, with_height
from enline import parts as pieces_of_line
from enplan import X1
from forms import bend, soft
from kit import Asset, Mesh, Tint, srgb
from things import at, ball, dim, level, quad
from walls import on

RED, GREEN_ = srgb("#c23a2c", "trim"), srgb("#3f8a5a", "trim")
CRUST: Tint = srgb("#c08a4c", "linoleum")
INK, SLIP = srgb("#26282e", "paper"), (0.95, 0.93, 0.85, 0)
LINE: Tint = (0.62, 0.61, 0.54, 0)


# --- What goes to and fro
def star_whole(p: Mesh, part: str = "both", r: float = 0.031, back: bool = False) -> None:
    """A star of short crust with red sugar on it. part: `both` all of it, `rest` with one point bitten off."""
    t = np.arange(10) * math.pi / 5 + math.pi / 2
    o = np.c_[np.cos(t), np.sin(t)] * np.where(np.arange(10) % 2 == 0, r, r * 0.53)[:, None]
    # The bite goes through its second point: three teeth deep
    a, b = o[2] * 0.52 + o[1] * 0.48, o[2] * 0.42 + o[3] * 0.58
    s = np.linspace(0, 1, 13)
    inward = -o[2] / np.linalg.norm(o[2])
    bite = a + (b - a) * s[:, None] + inward * (0.0062 * np.sin(s * math.pi) + 0.0017 * np.abs(np.sin(s * 3 * math.pi)))[:, None]
    for q in (o if part == "both" else np.vstack([o[:2], bite, o[3:]]),):
        mid, n = q.mean(0), len(q)
        lay = [((q - mid) * k + mid, z) for k, z in ((0.95, 0.0), (1.0, 0.0022), (0.985, 0.0058), (0.90, 0.0074))]
        for ((u, z0), (v, z1)), c in zip(zip(lay, lay[1:], strict=False), (dim(CRUST, 0.62), CRUST, dim(CRUST, 1.12)), strict=True):
            p.add(np.vstack([np.c_[u, np.full(n, z0)], np.c_[v, np.full(n, z1)]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "linoleum", c)
        fan(p, np.c_[lay[-1][0], np.full(n, 0.0074)], (*mid, 0.0082), "trim", RED)
        if back:
            fan(p, np.c_[lay[0][0], np.zeros(n)][::-1], (*mid, 0.0), "linoleum", dim(CRUST, 0.8))


def fan(p: Mesh, o: np.ndarray, mid: Sequence[float], mat: str, tint: Tint) -> None:
    n = len(o)
    p.add(np.vstack([o, [mid]]), [(i, (i + 1) % n, n) for i in range(n)], mat, tint)


def slip_folded(p: Mesh) -> None:
    """Folded once, standing like a tent, 0.031 wide."""
    for k, (y, lean) in enumerate(((-0.0062, -11), (0.0062, 11))):
        with at(p, (0, y, 0.0004), 0, pitch=lean):
            for f in (1, -1):
                p.poly([(-0.0155, -0.0002 * f, 0), (0.0155, -0.0002 * f, 0), (0.0155, -0.0002 * f, 0.0325), (-0.0155, -0.0002 * f, 0.0325)][::f], "paper", SLIP if (k + f) % 2 else dim(SLIP, 0.93))


def star_load(p: Mesh) -> None:
    """In the open wagon, its floor at 0, the wagon along x: the star on edge so that one sees all of it from beside the line, the slip behind it."""
    with at(p, (-0.030, 0.0065, 0.0262), pitch=78):
        star_whole(p, back=True)
    with at(p, (0.040, 0, 0)):
        slip_folded(p)


def packet(p: Mesh) -> None:
    """No larger than a walnut that has done well: paper the blue of her coat when they met, a ribbon that has been tied three times."""
    blue, r = (0.10, 0.42, 1.0, 0), srgb("#e6d8a8", "cloth_plain")
    w, d, h = 0.0205, 0.0180, 0.0370
    soft(p, (-w, -d, 0), (w, d, h), 0.0022, "paper", blue, "b")
    p.box((-0.0028, -d - 0.0004, 0), (0.0028, d + 0.0004, h + 0.0004), "cloth_plain", r, skip="b")
    p.box((-w - 0.0004, -0.0028, 0), (w + 0.0004, 0.0028, h + 0.0006), "cloth_plain", r, skip="b")
    for s in (-1, 1):
        q = bend([(0, 0, h + 0.0012), (s * 0.010, 0.003, h + 0.0092), (s * 0.0195, 0.001, h + 0.0082), (s * 0.0180, -0.003, h + 0.0030), (s * 0.007, -0.002, h + 0.0016), (0, 0, h + 0.0014)], 4)
        p.tube(q, 0.0017, "cloth_plain", 7, r, caps=False)
        p.tube(bend([(0, 0, h + 0.0012), (s * 0.008, -0.010, h + 0.0022), (s * 0.016, -d - 0.0016, h + 0.0004), (s * 0.018, -d - 0.0030, h - 0.010)], 3), 0.0015, "cloth_plain", 7, r)
    ball(p, (0, 0, h + 0.0020), 0.0032, "cloth_plain", r, 10, 6)


def packet_load(p: Mesh) -> None:
    with at(p, (0.004, 0, 0), 5):
        packet(p)


# --- Where they arrive
def on_the_bench(a: Asset) -> None:
    """On a square of green felt under the lamp, in the bench's frame at its top: the star, and the slip opened: one square, half his green, half her red, as no day on the plan in the hall has it but the next."""
    p = a.near
    with at(p, (0.185, -0.232, 0.0004), -9):
        quad_up(p, -0.088, -0.052, 0.088, 0.052, 0.0016, "carpet", srgb("#1e3a2e", "carpet"))
        with piece(a, "star_whole", "comes", "star found", "bitten"), at(p, (-0.048, 0.004, 0.0030), 9):
            star_whole(p, "both", 0.029)
        with at(p, (-0.048, 0.004, 0.0030), 9):  # put down again where it lay
            there = frame_here(p)
        LATER.append(lambda: fetched(a, "star_bitten", "bitten", lambda q: star_whole(q, "rest", 0.029), there, (-0.79, 5.68), (0.03, -0.06, 0.36), 0.36, "bench"))
        with piece(a, "slip", "comes", "star found"), at(p, (0.040, 0.004, 0.0030), 1):
            w, h = 0.066, 0.058
            p.grid(lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * h, 0.0012 + 0.0062 * np.abs(2 * u - 1) ** 1.6], 10, 1, "paper", SLIP)
            lift = lambda x: 0.0015 + 0.0062 * abs(2 * x / w) ** 1.6
            k = 0.0195
            for x0, x1, c in ((-k, 0.0, RED), (0.0, k, GREEN_)):
                p.poly([(x0, -k, lift(x0)), (x1, -k, lift(x1)), (x1, k, lift(x1)), (x0, k, lift(x0))], "trim", c)
            for q in ((-k - 0.0014, -k - 0.0014, k + 0.0014, -k), (-k - 0.0014, k, k + 0.0014, k + 0.0014), (-k - 0.0014, -k, -k, k), (k, -k, k + 0.0014, k)):
                p.poly([(q[0], q[1], lift(q[0]) + 0.0002), (q[2], q[1], lift(q[2]) + 0.0002), (q[2], q[3], lift(q[2]) + 0.0002), (q[0], q[3], lift(q[0]) + 0.0002)], "paper", INK)


def quad_up(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, mat: str, tint: Tint) -> None:
    p.box((x0, y0, 0), (x1, y1, z), mat, tint, skip="b")


def on_her_plate(a: Asset) -> None:
    """In the frame of her plate, its floor at 0: a napkin the red of her hours, folded in four; the packet on it; and, the next time one looks, an egg in her cup (enkitchen.table gives that its place)."""
    p = a.near
    with at(p, (0, 0, 0.0072), 8):
        red = srgb("#a33a30", "cloth_plain")
        soft(p, (-0.043, -0.043, 0), (0.043, 0.043, 0.0052), 0.0024, "cloth_plain", red, "b")
        for q in ((-0.043, 0.026, 0.043, 0.029), (0.026, -0.043, 0.029, 0.026)):  # a stripe woven in along two sides
            level(p, *q, 0.0054, "cloth_plain", srgb("#d8ceb4", "cloth_plain"))
    with piece(a, "packet_found", "comes", "packet found"), at(p, (0, 0, 0.0128), 0):
        packet(p)


def fetched(a: Asset, name: str, when: str, draw: Callable[[Mesh], None], there: np.ndarray, b: tuple[float, float], lamp: tuple[float, float, float], much: float, room: str) -> None:
    """Where another thing has stood no light was ever baked. So this is lit elsewhere, under the stairs, where it is shut and empty, in a box of its own under a lamp that hangs as the true one does, and the deed swings it across, light and all (as her_plate in tools/home/tonight.py).
    there: its frame where it shall stand, over the floor; b: the middle of its box; lamp: from there."""
    p = a.near
    z = float(there[2, 3])
    c, yaw = there[:2, 3], math.degrees(math.atan2(there[1, 0], there[0, 0]))
    x0, x1, y0, y1, z0, z1 = b[0] - 0.19, b[0] + 0.19, b[1] - 0.19, b[1] + 0.19, z - 0.0008, z + lamp[2] + 0.14
    for q in (((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)), ((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1)), ((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)),
              ((x1, y1, z1), (x0, y1, z1), (x0, y1, z0), (x1, y1, z0)), ((x0, y1, z1), (x0, y0, z1), (x0, y0, z0), (x0, y1, z0)), ((x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (x1, y0, z0))):
        p.poly(q, "plaster", (0.22, 0.17, 0.11, 0))
    a.lamp("table", (b[0] + lamp[0], b[1] + lamp[1], z + lamp[2]), much, size=0.035, room=room)
    for _ in range(6):  # the light is worked out finely only where a face could be
        a.floor([(x0 + 0.03, y0 + 0.03), (x1 - 0.03, y0 + 0.03), (x1 - 0.03, y1 - 0.03), (x0 + 0.03, y1 - 0.03)], 0, "wood")
    m, d, far = np.array(b), c - np.array(b), 20.0
    long = float(np.hypot(*d))
    hinge = (m + c) / 2 + np.array((-d[1], d[0])) / long * math.sqrt(far**2 - long**2 / 4)
    turn = 2 * math.degrees(math.asin(long / 2 / far))
    first = len(p.verts)
    with at(p, (*b, z), yaw - turn):
        draw(p)
    v = np.vstack(p.verts[first:])
    a.piece(name, tuple((v.min(0) - 0.0004).tolist()), tuple((v.max(0) + 0.0004).tolist()), "swings", when, hinge=(float(hinge[0]), float(hinge[1])), turn=turn, takes=0.05)


def frame_here(p: Mesh) -> np.ndarray:
    """The frame one is in, over the floor of the house."""
    return np.linalg.inv(p.frames[1]) @ p.frames[-1]


def egg_cup(p: Mesh, rim: Tint, china: Tint, egg: bool) -> None:
    p.lathe([(0.021, 0), (0.022, 0.003), (0.008, 0.012), (0.0075, 0.018), (0.020, 0.032), (0.0235, 0.048), (0.0225, 0.049), (0.018, 0.034), (0.0004, 0.026)], "glaze", 22, tint=china)
    p.lathe([(0.0212, 0.0405), (0.0228, 0.0435)], "glaze", 22, tint=rim)
    if egg:
        t = np.r_[np.linspace(1.15, 2.72, 8), 2.90, 3.03, math.pi]
        p.lathe([(max(0.0004, 0.0212 * math.sin(k)), 0.0545 - 0.0285 * math.cos(k)) for k in t], "glaze", 22, tint=srgb("#d9a878", "glaze"))


def breakfast_egg(a: Asset, rim: Tint, china: Tint) -> None:
    """Her cup waits for its egg; the next time one looks there is one in it."""
    p = a.near
    with piece(a, "cup_empty", "goes", "laid"):
        egg_cup(p, rim, china, False)
    there = frame_here(p)
    LATER.append(lambda: fetched(a, "cup_egg", "laid", lambda q: egg_cup(q, rim, china, True), there, (-0.36, 5.68), (0.13, 0.06, 0.40), 0.045, "kitchen"))


LATER: list[Callable[[], None]] = []
"""What has to be built in the house's own frame, once whoever noticed it has left theirs."""


def afterwards() -> None:
    while LATER:
        LATER.pop(0)()


# --- The board
LENS = 0.0165


def lens(p: Mesh, u: float, w: float, hue: Sequence[float] | None, dull: Tint) -> None:
    """A lamp in the board: a rim of brass, a lens. hue: burning, a dome over the dead one."""
    with at(p, (u, -0.0205, w), pitch=90):
        if hue is None:
            p.lathe([(LENS + 0.0052, 0), (LENS + 0.0052, 0.0042), (LENS + 0.0020, 0.0060), (LENS, 0.0044)], "chrome", 18, tint=BRASS)
            p.lathe([(LENS, 0.0020), (LENS * 0.72, 0.0036), (LENS * 0.38, 0.0045), (0.0004, 0.0048)], "glass_dark", 14, tint=dull)
        else:
            steps = ((LENS * 1.06, 0.0068, 0.16), (LENS * 0.76, 0.0098, 0.30), (LENS * 0.40, 0.0118, 0.62), (0.0004, 0.0124, 0.95))
            glow_ = np.repeat([(*(min(1.0, c + (1 - c) * 0.35 * i / 3) for c in hue), k) for i, (_, _, k) in enumerate(steps)], 15, 0)
            p.lathe([(r, z) for r, z, _ in steps], "lit", 14, tint=glow_)  # type: ignore[arg-type]


def way(p: Mesh, pts: Sequence[tuple[float, float]], wide: float = 0.0062, tint: Tint = LINE, dash: tuple[float, float] | None = None, y: float = -0.0212) -> None:
    """A painted line. dash: so long, so far apart."""
    q = np.array(pts, float)
    if dash:
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        for k in np.arange(0, s[-1] - dash[0] * 0.6, dash[0] + dash[1]):
            e = np.clip([k, k + dash[0]], 0, s[-1])
            way(p, [(float(np.interp(v, s, q[:, 0])), float(np.interp(v, s, q[:, 1]))) for v in e], wide, tint, None, y)
        return
    d = np.gradient(q, axis=0) if len(q) > 2 else np.repeat(q[1:] - q[:1], 2, 0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    n = np.c_[-d[:, 1], d[:, 0]] * wide / 2
    m = len(q)
    v = np.vstack([np.c_[(q + n)[:, 0], np.full(m, y), (q + n)[:, 1]], np.c_[(q - n)[:, 0], np.full(m, y), (q - n)[:, 1]]])
    p.add(v, [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], "trim", tint)


def round_(x0: float, z0: float, x1: float, z1: float, r: float) -> list[tuple[float, float]]:
    """A closed loop with round corners."""
    out = []
    for cx, cz, a in ((x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180), (x1 - r, z0 + r, 270)):
        out += [(cx + r * math.cos(math.radians(a + k)), cz + r * math.sin(math.radians(a + k))) for k in range(0, 91, 15)]
    return [*out, out[0]]


BOARD = (2.02, 2.06, 0.54)
"""Its middle along the wall (y), how wide, how high."""
LOW = 1.02


def model_board(a: Asset) -> None:
    """Out of the tower he kept: a black board with the line on it and a lamp wherever something may stand. He has painted the house over the junction. At the left the kitchen, a cup; at the right his bench, a hammer; between them the line, once round at either end. A stub goes up by steps to a red lamp:
    that block is occupied. Below, in broken lines, half painted out, the branch. An amber lamp burns while something is on its way, a white one where something waits for one of them."""
    p = a.near
    m, wide, high = BOARD
    with on(p, "E", X1, m, LOW + high / 2):
        h, k = wide / 2, high / 2
        soft(p, (-h, -0.030, -k), (h, 0, -k + 0.030), 0.004, "oak", dim(WOOD, 0.8), "k")
        soft(p, (-h, -0.030, k - 0.030), (h, 0, k), 0.004, "oak", dim(WOOD, 0.8), "k")
        for s in (-1, 1):
            soft(p, (min(s * h, s * (h - 0.030)), -0.0298, -k + 0.030), (max(s * h, s * (h - 0.030)), 0, k - 0.030), 0.004, "oak", dim(WOOD, 0.8), "k")
            for w in (-k + 0.015, k - 0.015):
                with at(p, (s * (h - 0.015), -0.030, w), pitch=90):
                    p.lathe([(0.0062, 0), (0.0050, 0.0020), (0.0004, 0.0028)], "chrome", 12, tint=BRASS)
        quad(p, -h + 0.030, -k + 0.030, h - 0.030, k - 0.030, "paint", (0.020, 0.024, 0.023, 0), -0.0200)
        # The line
        z = -0.035
        way(p, round_(-0.90, z - 0.105, -0.52, z + 0.105, 0.075))
        way(p, round_(0.56, z - 0.105, 0.90, z + 0.105, 0.075))
        way(p, [(-0.52, z), (0.56, z)])
        s = np.linspace(0, 1, 9)
        up = [(float(-0.06 + 0.10 * t), float(z + 0.085 * t * t * (3 - 2 * t))) for t in s]
        way(p, up)
        steps = [(0.04, z + 0.085)]
        for i in range(4):  # the stairs
            x, w = steps[-1]
            steps += [(x + 0.036, w), (x + 0.036, w + 0.027)]
        for q in zip(steps, steps[1:], strict=False):
            way(p, q)
        way(p, [(0.184, z + 0.193), (0.262, z + 0.193)])
        off = [(float(0.16 + 0.12 * t), float(z - 0.120 * t * t * (3 - 2 * t))) for t in s] + [(0.30, z - 0.120), (0.46, z - 0.120)]
        way(p, off, 0.0056, dim(LINE, 0.42), (0.022, 0.017))
        for x in (-0.36, -0.20, 0.40):  # joints, where one block ends and the next begins
            way(p, [(x, z - 0.012), (x, z + 0.012)], 0.0036)
        # Whose end is whose
        with at(p, (-0.71, 0, z)):  # a cup
            way(p, [(-0.030, 0.026), (-0.024, -0.020), (0.016, -0.020), (0.022, 0.026), (-0.030, 0.026)], 0.0052)
            way(p, [(0.021, 0.016), (0.036, 0.012), (0.034, -0.006), (0.018, -0.008)], 0.0046)
            way(p, [(-0.040, -0.030), (0.034, -0.030)], 0.0046)
        with at(p, (0.73, 0, z)):  # a hammer
            way(p, [(0.0, -0.046), (0.0, 0.020)], 0.0070)
            way(p, [(-0.036, 0.027), (0.028, 0.027)], 0.0150)
        # The lamps
        red, amber, white, green = (1.0, 0.07, 0.02), (1.0, 0.44, 0.04), (1.0, 0.78, 0.50), (0.10, 1.0, 0.30)
        d_red, d_amber, d_clear = (0.42, 0.05, 0.03, 0), (0.40, 0.20, 0.04, 0), (0.34, 0.33, 0.30, 0)
        for name, u, w, hue, dull, does in (
            ("board_star", -0.280, z, amber, d_amber, ("snack", "star found")), ("board_packet", 0.480, z, amber, d_amber, ("packet sent", "packet found")),
            ("board_bench", 0.90, z, white, d_clear, ("star found", "bitten")), ("board_kitchen", -0.90, z, white, d_clear, ("packet found", "")), ("board_branch", 0.46, z - 0.120, white, d_clear, ("home", "")),
        ):
            lens(p, u, w, None, dull)
            with piece(a, name, "comes", *does):
                lens(p, u, w, hue, dull)
        for u, w, hue, dull in ((0.290, z + 0.193, red, d_red), (-0.52, z, green, d_clear), (0.56, z, green, d_clear)):
            lens(p, u, w, None, dull)
            lens(p, u, w, hue, dull)
        a.lamp("figure", (0.290, -0.055, z + 0.193), 0.010, (1.0, 0.07, 0.02), 0.02, room="living")
        # A strip lamp over it, as over a picture: a tube of brass on two arms
        for s_ in (-1, 1):
            p.tube(bend([(s_ * 0.24, -0.004, k - 0.010), (s_ * 0.24, -0.060, k + 0.028), (s_ * 0.24, -0.125, k + 0.030)], 3), 0.0048, "chrome", 9, dim(BRASS, 0.8))
        t = np.linspace(math.radians(-20), math.radians(200), 13)
        shell = np.array([(x, -0.130 + 0.020 * math.cos(q), k + 0.022 + 0.020 * math.sin(q)) for x in (-0.36, 0.36) for q in t])
        f = [(i, i + 1, 14 + i, 13 + i) for i in range(12)]
        p.add(shell, f, "paint", srgb("#24402f", "paint"), smooth=True)
        p.add(shell * (1, 1, 1), [q[::-1] for q in f], "lit", (1.0, 0.62, 0.28, 0.13), smooth=True)
        p.tube([(-0.34, -0.130, k + 0.024), (0.34, -0.130, k + 0.024)], 0.0085, "lit", 10, (1.0, 0.72, 0.40, 0.8))
        for x in (-0.24, 0.0, 0.24):
            a.lamp("figure", (x, -0.130, k + 0.008), 0.020, (1.0, 0.52, 0.18), 0.03, room="living")


def order_hoop(p: Mesh) -> None:
    """Bamboo bent to a ring on a long stick: with it one stood by the line and held up orders to a train that did not stop, and whoever leaned out put an arm through it. A slip is still in its clip."""
    cane = srgb("#4a2f1a", "oak")
    """Dark from forty years of hands and coal smoke: pale, it was lost against the paper."""
    with on(p, "E", X1, 0.66, 0.60), at(p, (0, -0.030, 0), roll=3):
        t = np.radians(np.linspace(-90, 262, 41))
        hoop = np.c_[0.19 * np.cos(t), 0.006 * np.sin(t * 0.5), 0.86 + 0.215 * np.sin(t)]
        p.tube(np.vstack([[(0.0, 0.004, 0.0), (0.001, 0.004, 0.30), (0.0, 0.003, 0.60)], hoop]), [0.0105, 0.0100, 0.0092, *np.linspace(0.0086, 0.0066, 41)], "oak", 8, cane)
        for z in (0.17, 0.36, 0.55):  # its knots
            p.lathe([(0.0098, z - 0.006), (0.0122, z), (0.0098, z + 0.006)], "oak", 12, (0.0, 0.004, 0), dim(cane, 0.8))
        for z in (0.615, 0.628, 0.641):  # bound with wire where ring and stick meet
            p.lathe([(0.0122, z - 0.004), (0.0140, z), (0.0122, z + 0.004)], "metal", 12, (0.0, 0.003, 0), IRON)
        with at(p, (0.0, -0.016, 1.074)):  # the clip at the top of the ring, and what is in it
            p.box((-0.014, -0.004, -0.004), (0.014, 0.004, 0.012), "chrome", BRASS)
            for f in (1, -1):
                p.poly([(-0.030, -0.0044 - 0.0002 * f, 0.004), (0.032, -0.0050 - 0.0002 * f, 0.004), (0.030, -0.013, -0.082), (-0.031, -0.010, -0.080)][::-f], "paper", (0.80, 0.86, 0.70, 0))


def over_shelf(y: float) -> float:
    """How high over the floor the shelf along the right wall hangs there, its underside."""
    return float(np.interp(reach("stem", 1, y, -1), run(pieces_of_line()["stem"][0]), with_height("stem")[:, 2])) - BED - 0.018


def long_wall(a: Asset) -> None:
    m, wide, high = BOARD
    room = over_shelf(m + wide / 2) - LOW - high
    assert room > 0.02, f"the board runs into the shelf by {room:.3f}"
    model_board(a)
    order_hoop(a.near)
