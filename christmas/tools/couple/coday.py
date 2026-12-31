"""Where the young couple comes in and sits: the hooks by the door, the hall, and a living room nearly as empty as on the day they got the key. A sofa of blue tape, two folding chairs in it, the log on the television."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np
from bliving import round_toe
from boots import boot, fallen
from coplan import CEIL, FLOOR, FRONT, HOLES, X0, X1, Y0
from coradio import answering
from cothings import (
    BLACKPEN,
    BLUEPEN,
    BLUETAPE,
    CARD,
    HARD,
    IRON,
    NICKEL,
    PAGE,
    Pen,
    film,
    folding_chair,
    glass_of,
    hers,
    his,
    layered,
    lead,
    lying_flat,
    moving_box,
    roll_of_tape,
    strip,
    upright,
    wedding_paper,
    woven,
)
from cowalls import WHITE, bay_plan
from forms import bend, loops, oblong, raise_, soft
from gcloth import hung_up
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import sole
from lying import stamp
from prints import framed
from shell import hue
from small import blob, cable, carton
from things import (
    at,
    ball,
    dim,
    disc,
    level,
    light_bulb,
    quad,
    rounded,
    stocking,
    television,
)
from trees import tree
from walls import on

STEEL = srgb("#8d8474", "enamel")
"""The church hall's chairs: a brown grey nobody can have chosen."""
IVORY = srgb("#e4dcc6", "wool")
BRASS = srgb("#b08e48", "chrome")
WET: Tint = (0.16, 0.12, 0.09, 0)


# --- By the door
def coats(p: Mesh) -> None:
    """On the upper hooks: his, still wet at the shoulders, and hers beside it. The four hooks below are free."""
    for y, dye, long, wide, seed in ((1.3275, "#34414e", 0.76, 0.42, 7), (1.7575, "#9a4a34", 0.70, 0.38, 3)):
        with on(p, "W", -0.95, y, 1.655), at(p, (0, -0.026, 0)):
            t = srgb(dye, "wool")
            front = hung_up(p, long, wide / 2 - 0.02, wide / 2 + 0.035, "wool", t, seed=seed, lap=0.032, deep=0.066, stiff=0.5, arm=0.58, r=0.056, lapel=(0.30, 0.066), facing=dim(t, 1.16), lining=dim(t, 0.38), nu=46, nv=28)
            for g in (-1, 1):  # the heads of its sleeves
                with at(p, (g * (wide / 2 - 0.062), -0.027, -0.107), roll=g * 32, scale=(0.046, 0.0225, 0.026)):
                    ball(p, (0, 0, 0), 1.0, "wool", t, 18, 9)
            for z in (0.36, 0.48, 0.60):
                with at(p, front(0.0, -z, 0.0125), pitch=90):
                    p.lathe([(0.0125, -0.003), (0.0135, 0.001), (0.0115, 0.0045), (0.0085, 0.0035), (0.0004, 0.0035)], "plastic", 18, tint=srgb("#2a2622", "plastic"))
            p.tube(bend([(-0.014, -0.018, -0.03), (-0.009, -0.032, 0.006), (0.0, -0.034, 0.014), (0.009, -0.032, 0.006), (0.014, -0.018, -0.03)], 2), 0.0026, "cloth_plain", 6, dim(t, 0.6), caps=False)


def his_boots(p: Mesh) -> None:
    """Stepped out of in a hurry, one over on its side, water round them."""
    up, down = boot("pac", "#6a4a2c", 0.24, near=200), fallen("pac", "#6a4a2c", 0.24)
    p.poly([(x, y, 0.0009) for x, y in blob(-0.66, 1.42, 0.17, 5, 26, 0.9)], "oak", WET)
    p.poly([(x, y, 0.0016) for x, y in blob(-0.64, 1.44, 0.10, 8, 22, 1.1)], "glass_dark", (1, 1, 1, 0))
    with at(p, (-0.70, 1.30, 0.0015), 82):
        stamp(p, up, round_toe)
    with at(p, (-0.62, 1.60, 0.0015), 128, scale=(-1, 1, 1)):
        stamp(p, down)


def prints(p: Mesh) -> None:
    """In at the door, round the divider, to the bay; there they stand side by side, and have stood; and back to where the boots are. Fewer and drier the further they go."""
    way = [((0.05, 0.62), 0), ((0.10, 1.35), -4), ((0.55, 2.02), -48), ((1.30, 2.28), -82), ((2.02, 2.12), -108), ((2.72, 1.62), -128), ((3.30, 1.02), -142)]
    n = 0
    for k, ((x, y), yaw) in enumerate(way):
        a = math.radians(yaw)
        for s in (-1, 1):
            d = (s * 0.075 * math.cos(a) - 0.17 * s * math.sin(a) * -1 * 0.0, s * 0.075 * math.sin(a))
            f = 0.16 * s
            q = (x + d[0] - f * math.sin(a), y + d[1] + f * math.cos(a))
            dry = 0.9 + 0.09 * n
            sole(p, *q, yaw + 4 * s, s < 0, "oak", dim(WET, dry), 1.0)
            n += 1
    for s in (-1, 1):  # here he stood
        sole(p, 3.72 + 0.085 * s, 0.74 + 0.015 * s, 180 - 7 * s, s > 0, "oak", dim(WET, 0.8), 1.0)
        p.poly([(x, y, 0.0009) for x, y in blob(3.72 + 0.085 * s, 0.73, 0.085, 4 + s, 20, 1.5)], "oak", dim(WET, 1.7))
    p.poly([(x, y, 0.005) for x, y in blob(3.80, 0.64, 0.035, 3, 18, 1.2)], "glass_dark", (1, 1, 1, 0))
    for (x, y), yaw, s in (((2.6, 2.05), 62, 1), ((1.2, 2.55), 96, -1), ((0.1, 2.05), 136, 1)):
        sole(p, x, y, yaw, s < 0, "oak", dim(WET, 1.9), 1.0)


def lights_box(p: Mesh) -> None:
    """What they were left with the house. A carton with a lid cut from another; on the lid the old man's sheet, squared, the eave drawn to scale, and the folding rule he measured it with."""
    old = srgb("#8f6f49", "paper")
    w, d, h = 0.46, 0.34, 0.23
    soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h - 0.01), 0.004, "paper", old, "bt")
    soft(p, (-w / 2 - 0.006, -d / 2 - 0.006, h - 0.055), (w / 2 + 0.006, d / 2 + 0.006, h), 0.004, "paper", dim(old, 1.12), "b")
    p.box((-w / 2 - 0.006, -d / 2 - 0.006, h - 0.056), (w / 2 + 0.006, d / 2 + 0.006, h - 0.055), "paper", dim(old, 0.4), skip="tlrfk")
    pen = Pen(upright(-d / 2 - 0.0007))
    e = pen.word("OUTDOOR LIGHTS", -0.185, 0.112, 0.024, 0.0022, 0.0, 1)
    pen.line([(-0.19, 0.102), (e, 0.102)], 0.0013)
    e = pen.word("2 X 25  RED GREEN", -0.185, 0.068, 0.013, 0.0014, 0.0, 2)
    pen.word("SPARE FUSES IN LID", -0.185, 0.044, 0.013, 0.0014, 0.0, 3)
    layered(p, pen, srgb("#3a383a", "paper"))
    for x0, x1, y0 in ((-w / 2 - 0.0075, -w / 2 - 0.0068, -0.02), (w / 2 + 0.0068, w / 2 + 0.0075, -0.02)):  # tape of another decade, dry and yellow
        p.box((x0, y0, 0.06), (x1, y0 + 0.045, h - 0.012), "plastic", srgb("#b08a4c", "plastic"))
    with at(p, (0.01, 0.0, h + 0.0012), 7):
        plan_of_lights(p)
    with at(p, (0.045, -0.105, h + 0.003), -9):
        rule_(p)
    with at(p, (-0.31, 0.03, 0.0)), at(p, (0, 0, 0.0125), 40, 0, 90):  # one bulb over
        p.lathe([(0.0055, -0.018), (0.0062, -0.017), (0.0062, 0.0)], "chrome", 14, tint=BRASS)
        p.lathe(rounded([(0.0062, 0.0), (0.0105, 0.008), (0.0123, 0.020), (0.0085, 0.032), (0.0004, 0.040)], 3), "glaze", 18, tint=srgb("#1f6a3a", "glaze"))


def plan_of_lights(p: Mesh) -> None:
    w, d = 0.279, 0.216
    p.poly([(-w / 2, -d / 2, 0), (w / 2, -d / 2, 0), (w / 2, d / 2, 0), (-w / 2, d / 2, 0)], "paper", srgb("#ddd6bd", "paper"))
    grid, pen = Pen(lying_flat(0.0006)), Pen(lying_flat(0.0010))
    for i in range(1, 43):
        x = -w / 2 + i * 0.0065
        grid.line([(x, -d / 2 + 0.003), (x, d / 2 - 0.003)], 0.00035)
    for i in range(1, 33):
        z = -d / 2 + i * 0.0065
        grid.line([(-w / 2 + 0.003, z), (w / 2 - 0.003, z)], 0.00035)
    grid.into(p, srgb("#a9bccb", "paper"))
    x0, x1, z = -0.122, 0.122, 0.030
    pen.line([(x0, z), (x1, z)], 0.0013)
    pen.line([(x0 + 0.004, z), (x0 + 0.028, z + 0.030), (x1 - 0.028, z + 0.030), (x1 - 0.004, z)], 0.0010)
    pen.line([(x0 + 0.006, z), (x0 + 0.006, z - 0.045), (x1 - 0.006, z - 0.045), (x1 - 0.006, z)], 0.0008)
    for a, b in ((-0.082, 0.016), (-0.044, 0.016), (0.048, 0.044)):
        pen.line([(a, z - 0.012), (a + b, z - 0.012), (a + b, z - 0.030), (a, z - 0.030), (a, z - 0.012)], 0.0007)
    pen.line([(0.004, z - 0.045), (0.004, z - 0.013), (0.018, z - 0.013), (0.018, z - 0.045)], 0.0008)
    e = pen.word("12 IN", -0.030, z - 0.066, 0.0065, 0.0008, 0)
    pen.line([(x0 + 0.02, z - 0.063), (-0.034, z - 0.063)], 0.0006)
    pen.line([(e, z - 0.063), (x1 - 0.02, z - 0.063)], 0.0006)
    pen.word("START AT DOWNSPOUT", x0, z + 0.048, 0.0068, 0.0009, 0)
    pen.line([(x0 + 0.002, z + 0.045), (x0 + 0.002, z + 0.010)], 0.0008)
    pen.word("RED FIRST. THEN GREEN.", x0, z - 0.088, 0.0068, 0.0009, 0)
    pen.word("DO NOT PULL FROM THE MIDDLE", x0, z - 0.103, 0.0056, 0.0008, 0)
    layered(p, pen, HARD, way=(0, 0, 1))
    red, green = srgb("#a83a30", "paper"), srgb("#3f7a4c", "paper")
    for i in range(37):
        x = x0 + (x1 - x0) * i / 36
        disc(p, (x, z - 0.0035, 0.0016), 0.0017, "paper", red if i % 2 == 0 else green, 8)


def rule_(p: Mesh) -> None:
    """Of boxwood, folded in six, brass at its joints."""
    wood = srgb("#c9a75c", "paper")
    for i in range(3):
        z = 0.0038 * i
        soft(p, (-0.112 + 0.002 * i, -0.008, z), (0.112 - 0.002 * i, 0.008, z + 0.0035), 0.001, "paper", wood)
    level(p, -0.105, -0.0075, 0.105, -0.0068, 0.01145, "paper", (0.02, 0.02, 0.02, 0))
    for i in range(49):
        x = -0.100 + 0.2 * i / 48
        level(p, x - 0.0003, -0.0075, x + 0.0003, -0.0075 + (0.0075 if i % 8 == 0 else 0.005 if i % 4 == 0 else 0.0032), 0.0117, "paper", (0.02, 0.02, 0.02, 0))
    for s in (-1, 1):
        p.lathe([(0.0062, 0), (0.0058, 0.0009), (0.0005, 0.0012)], "chrome", 14, (s * 0.101, 0.0005, 0.0113), BRASS)


def entry(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    coats(p)
    his_boots(p)
    prints(p)
    with at(p, (-0.66, 2.36, 0), 83):
        lights_box(p)
        a.solid_box(-0.23, -0.17, 0.23, 0.17, 0.24)
    woven(p, first)


# --- The living room
SOFA = (3.22, 1.62, 5.32, 2.52)
"""Two feet of tape for each foot of it: x0, y0, x1, y1, in a frame of its own, where it looks to +y."""


@contextmanager
def before_the_fire(p: Mesh) -> Iterator[None]:
    """Where the sofa will stand: its back to the front door, so that whoever comes in sees two empty chairs from behind and the log burning between them."""
    with at(p, (3.92, 2.20, 0), -90), at(p, (-(SOFA[0] + SOFA[2]) / 2, -(SOFA[1] + SOFA[3]) / 2, 0)):
        yield


def taped_sofa(p: Mesh) -> None:
    """The sofa they are saving for, life size: its outline, its two arms, the line between its cushions; a foot of tape still to go, and the roll on the end of it."""
    x0, y0, x1, y1 = SOFA
    e = 0.012
    strip(p, (x0 - 0.01, y0 + e), (x1 + 0.008, y0 + e), seed=1)
    strip(p, (x0 + e, y0 - 0.006), (x0 + e, y1 + 0.01), 0.0019, seed=2)
    strip(p, (x1 - e, y0 - 0.01), (x1 - e, y1 + 0.004), 0.0019, seed=3)
    strip(p, (x0 - 0.004, y1 - e), (x0 + 1.02, y1 - e), 0.0026, seed=4)
    strip(p, (x0 + 1.0, y1 - e - 0.002), (x1 - 0.42, y1 - e + 0.001), 0.0032, seed=5)
    for x in (x0 + 0.20, x1 - 0.20):
        strip(p, (x, y0 + 0.02), (x, y1 - 0.02), 0.0032, seed=round(x * 10))
    strip(p, (x0 + 0.20, y0 + 0.22), (x1 - 0.20, y0 + 0.225), 0.0026, seed=8)
    with at(p, (x1 - 0.345, y1 - 0.105, 0.0008), 20):
        roll_of_tape(p)
    # the end that is still on the roll, standing up off the floor
    q = bend([(x1 - 0.44, y1 - 0.013, 0.0035), (x1 - 0.40, y1 - 0.016, 0.004), (x1 - 0.36, y1 - 0.022, 0.006), (x1 - 0.33, y1 - 0.034, 0.010), (x1 - 0.306, y1 - 0.062, 0.013)], 3)
    up = np.interp(np.linspace(0, 1, len(q)), (0, 0.3, 1), (0.0, 0.25, 1.0))
    lo, hi = q + np.c_[0 * up, -0.012 * (1 - up), -0.012 * up * 0.9], q + np.c_[0 * up, 0.012 * (1 - up), 0.012 * up]
    n = len(q)
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    p.add(np.vstack([lo, hi]), f, "paper", BLUETAPE, smooth=True)
    p.add(np.vstack([lo, hi]) - (0, 0.0004, 0.0004), [r[::-1] for r in f], "paper", dim(BLUETAPE, 0.8), smooth=True)
    with at(p, (0, 0, 0.0026)), at(p, (x0 + 1.17, y0 + 0.0095, 0), 180, pitch=-90):  # written on the tape in front, to be read from the chairs' side
        hers(p, "SOFA", 0.0, -0.0075, 0.0145, -0.0004, 3)


def knitting(p: Mesh) -> None:
    """On her chair: a cushion in yellow, and on it a jacket for somebody half a yard long, one sleeve short, on two needles; the ball has not gone far."""
    from things import puff
    puff(p, (-0.175, -0.175, 0.436), (0.175, 0.165, 0.484), 0.024, "cloth_plain", hue("#d2a648", "cloth_plain"), 0.012, 4, wob=0.003, seed=3, piped=("ft", "kt", "lt", "rt"))
    z = 0.4975
    n = 20

    def lies(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """A yoke from hem to neck, with one short sleeve set in at the left."""
        x, y = (u - 0.5) * 2, v
        wide = np.interp(y, (0, 0.55, 0.62, 0.9, 1.0), (0.094, 0.090, 0.089, 0.070, 0.045))
        left = np.interp(y, (0, 0.55, 0.60, 0.86, 0.95, 1), (0, 0, 0.058, 0.046, 0, 0)) * (x < 0) * np.clip((-x - 0.72) / 0.28, 0, 1)
        return np.c_[x * wide - left, -0.095 + 0.19 * y, z + 0.0035 + 0.0026 * np.sin(x * 9 + 1) * np.sin(y * 11) + 0.0035 * np.cos(x * math.pi / 2)]

    with at(p, (0.01, -0.01, 0), 14):
        p.grid(lies, n, n, "wool", IVORY)
        edge = lies(np.linspace(0, 1, 27), np.zeros(27))
        p.tube(edge, 0.0036, "wool", 6, IVORY, caps=False)
        for u in (0.0, 1.0):
            p.tube(lies(np.full(27, u), np.linspace(0, 1, 27)), 0.0034, "wool", 6, IVORY, caps=False)
        for k in range(3):  # ribs above the hem
            p.tube(lies(np.linspace(0.02, 0.98, 25), np.full(25, 0.05 + 0.035 * k)) + (0, 0, 0.0012), 0.0014, "wool", 4, dim(IVORY, 0.9), caps=False)
        steel = srgb("#8d96a0", "chrome")
        top = 0.0985
        for q0, q1 in (((-0.13, top, z + 0.0115), (0.115, top + 0.004, z + 0.011)), ((0.105, top - 0.03, z + 0.018), (-0.085, top + 0.055, z + 0.013))):
            q0_, q1_ = np.array(q0), np.array(q1)
            p.tube([q0_, q0_ + (q1_ - q0_) * 0.95, q1_], [0.0021, 0.0021, 0.0004], "chrome", 9, steel)
            ball(p, q0_, 0.0052, "plastic", srgb("#a8603c", "plastic"), 12, 7)
        for i in range(17):
            x = -0.045 + 0.0056 * i
            t = np.linspace(-0.6, 3.7, 6)
            p.tube(np.c_[np.full(6, x) + 0.001 * np.linspace(-1, 1, 6), top + 0.0005 + 0.0040 * np.cos(t), z + 0.0115 + 0.0040 * np.sin(t)], 0.0016, "wool", 4, IVORY, caps=False)
    c = np.array([0.115, -0.115, 0.484 + 0.041])
    yarn(p, c, 0.037, IVORY)
    cable(p, [c + (-0.03, 0.022, -0.01), (0.085, -0.055, 0.500), (0.115, 0.01, 0.5025), (0.118, 0.07, 0.508), (0.085, 0.105, 0.5095)], 0.0014, IVORY, 5, 5, "wool")


def yarn(p: Mesh, c: np.ndarray, r: float, tint: Tint, seed: int = 3) -> None:
    ball(p, c, r, "wool", tint, 20, 11)
    rng = np.random.default_rng(seed)
    for _ in range(11):
        w = rng.normal(size=3)
        w /= np.linalg.norm(w)
        e1 = np.cross(w, (0.3, 0.2, 0.9))
        e1 /= np.linalg.norm(e1)
        e2, t, o = np.cross(w, e1), np.linspace(0, 2 * math.pi, 15), rng.uniform(-0.35, 0.35) * r
        p.tube(c + w * o + math.sqrt(r * r - o * o) * 0.995 * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2), 0.0016, "wool", 4, dim(tint, float(rng.uniform(0.86, 1.02))), caps=False)


def seats(a: Asset) -> None:
    p = a.near
    x0, y0, x1, _ = SOFA
    # They look to the back wall: turned half round, a little toward each other
    for x, yaw, her in ((x0 + 0.68, 184, False), (x1 - 0.66, 174, True)):
        with at(p, (x, y0 + 0.47, 0), yaw):
            folding_chair(p, STEEL)
            a.solid_box(-0.2, -0.2, 0.2, 0.2, 0.8)
            if her:
                knitting(p)
    with at(p, ((x0 + x1) / 2 + 0.01, y0 + 0.50, 0), 4):  # what stands between them: a present nobody has opened, for it makes so good a table
        wedding_paper(p, 0.36, 0.34, 0.41, 5)
        a.solid_box(-0.16, -0.16, 0.16, 0.16, 0.45)
        milk_ = srgb("#e8e4d8", "glaze")
        with at(p, (0.095, -0.07, 0.4135)):
            glass_of(p, 0.034, 0.118, 0.052, milk_, 0.094)
        with at(p, (-0.105, 0.045, 0.4135)):
            glass_of(p, 0.034, 0.088, 0.024, srgb("#a5672c", "glaze"))
        with at(p, (0.03, 0.105, 0.4135), 24):
            program_guide(p)


def program_guide(p: Mesh) -> None:
    from prints import hang
    p.box((-0.07, -0.0925, 0), (0.07, 0.0925, 0.0042), "paper", PAGE, skip="b")
    with at(p, (0, 0, 0.0046), pitch=-90):
        hang(p, "wares", "tv_week", 0.14, 0.185, 0)


def the_log(a: Asset) -> None:
    """The television on a moving box, the log burning on it as it will all night; three stockings hang from the box, one the size of a thumb. Under the small window, straight across from the door."""
    p = a.near
    with at(p, (X1 - 0.36, 2.24, 0), -91.5):
        moving_box(p, 0.74, 0.50, 0.50, "BOOKS", ("(ALSO: IRON, HIS SKATES)",), 4, side="l")
        a.solid_box(-0.37, -0.25, 0.37, 0.25, 1.05)
        with at(p, (0, -0.235, 0.5005)):
            television(a, "living", 0.66, "fire", much=0.14, deep=0.40)
        with at(p, (-0.10, -0.045, 0.5005 + 0.66 * 0.8 + 0.001), 6):  # rabbit's ears
            p.lathe(rounded([(0.050, 0.0), (0.052, 0.008), (0.040, 0.022), (0.016, 0.031), (0.0005, 0.032)], 2), "plastic", 24, tint=srgb("#232327", "plastic"))
            for s, lean in ((-1, 34), (1, 27)):
                e = np.array([math.sin(math.radians(lean)) * s, 0.12, math.cos(math.radians(lean))])
                q = [np.array([s * 0.008, 0, 0.028]) + e * u for u in (0, 0.16, 0.16, 0.30, 0.30, 0.42)]
                p.tube(q, [0.0024, 0.0024, 0.0018, 0.0018, 0.0013, 0.0013], "chrome", 9)
                ball(p, q[-1], 0.0034, "chrome", PLAIN, 10, 6)
        for x, tall, dye, seed in ((-0.262, 0.33, "#8a1c1e", 1), (0.225, 0.34, "#24503a", 2), (0.035, 0.125, "#c89a3a", 3)):
            z = 0.482
            with at(p, (x, -0.2595, z)):
                for w in (-0.02,):
                    p.tube([(w * tall, 0.0095, 0.0), (w * tall, -0.012, 0.004)], 0.0011, "metal", 6, NICKEL)
                    p.lathe([(0.0052, 0), (0.0046, 0.0016), (0.0005, 0.0022)], "metal", 10, (w * tall, -0.0135, 0.003), NICKEL)
                with at(p, (0, 0.0015, 0.0)):
                    stocking(p, hue(dye, "wool"), cuff=srgb("#e2dac6", "wool"), tall=tall, full=0.35 if seed < 3 else 0.12)
    lead(p, "E", X1, 3.55, [(X1 - 0.045, 3.53, 0.10), (X1 - 0.052, 3.42, 0.0045), (X1 - 0.045, 3.05, 0.0045), (X1 - 0.052, 2.78, 0.0045), (X1 - 0.045, 2.68, 0.10), (X1 - 0.045, 2.60, 0.46), (X1 - 0.10, 2.40, 0.62)], hue="#1b1a1c")


def borrowed(a: Asset) -> None:
    """A recorder that is not theirs, beside the television on one more carton, its clock never set; on it, out of its case, the one tape they have. Whose it is he has written on their blue tape; what is on it she has, on the cassette."""
    from nineties import lead as cord
    from nineties import video_recorder, video_tape
    p = a.near
    with at(p, (X1 - 0.32, 1.46, 0), -90):  # square to the house: its numbers go on and off in a box of their own
        moving_box(p, 0.48, 0.38, 0.36, "STUFF 3", ("CURTAINS (TOO SHORT)",), 17)
        a.solid_box(-0.24, -0.19, 0.24, 0.19, 0.46)
        with at(p, (0.01, -0.005, 0.3605)):
            clock = video_recorder(p, clock="12:00")
            a.piece("clock", *clock, "blinks", when="set")
            quad(p, -0.186, 0.012, -0.108, 0.036, "paper", BLUETAPE, -0.1536)
            pen = Pen(upright(-0.1540))
            pen.word("AL'S", -0.178, 0.0165, 0.0135, 0.0019, 0.05, 2)
            layered(p, pen, BLACKPEN)
            with at(p, (-0.035, -0.02, 0.0935), 13):
                video_tape(p, 0, sleeve="#d8d2c0")
                pen = Pen(lying_flat(0.0258))
                pen.word("US", -0.078, 0.006, 0.030, 0.0030, 0.26, 4)
                pen.word("JUNE 8", -0.012, 0.008, 0.0175, 0.0019, 0.26, 5)
                pen.word("NEVER TAPE OVER", -0.078, -0.028, 0.0105, 0.0012, 0.26, 6)
                pen.line([(-0.078, -0.034), (0.030, -0.033)], 0.0010)
                layered(p, pen, BLUEPEN, way=(0, 0, 1))
                hers(p, "US", -0.078, 0.0070, 0.0110, -0.0528, 7)
        cord(p, [(-0.10, 0.145, 0.39), (-0.16, 0.20, 0.37), (-0.28, 0.225, 0.34), (-0.44, 0.215, 0.52), (-0.56, 0.17, 0.66)], 0.0030)
        cord(p, [(0.10, 0.145, 0.39), (0.17, 0.21, 0.34), (0.215, 0.255, 0.12), (0.32, 0.262, 0.004), (0.44, 0.262, 0.02), (0.505, 0.285, 0.20), (0.51, 0.292, 0.28)], 0.0024)
    a.deed("set", (X1 + 0.05, 2.0, X1 + 0.06, 2.01))  # inside the wall: nobody will


def the_day(p: Mesh) -> None:
    """On every table at the wedding stood a camera of cardboard, and everybody took the same people from too near. The first envelope from the drugstore, on the boards before his chair, where he has sat down to it: dealt out in two rows, those one keeps and those one does not."""
    from nineties import disposable_camera, snapshots
    from prints import hang
    with at(p, (5.04, 2.70, 0.0006), -62):
        snapshots(p, 4, many=0)
    for i, (x, y, yaw, name) in enumerate(((4.82, 2.42, -97, "church"), (4.83, 2.29, -86, "firstdance"), (4.81, 2.165, -91, "instant_couple"), (5.02, 2.33, -78, "moving"), (5.035, 2.345, -112, "firstdance"), (5.03, 2.32, -91, "church"))):
        with at(p, (x, y, 0.0010 + 0.0008 * max(0, i - 2)), yaw), at(p, pitch=-90):
            up = name != "moving"
            w, h = (0.098, 0.128) if up else (0.128, 0.098)
            quad(p, -w / 2, -h / 2, w / 2, h / 2, "glaze", srgb("#d9d7cf", "glaze"), 0)
            if i in (3, 4):  # face down
                continue
            hang(p, "snaps", name, w - 0.010, h - 0.010, -0.0003)
    with at(p, (5.20, 2.52, 0), -70):
        disposable_camera(p, 0)


def little_tree(a: Asset) -> None:
    """Two feet tall, on a box; it was marked down. A pillow case for a skirt; three parcels, one of them soft."""
    p = a.near
    with at(p, (5.86, FRONT - 0.50, 0), -9):
        moving_box(p, 0.52, 0.44, 0.46, "FRAGILE", ("NOT REALLY. TOWELS",), 9)
        a.solid_box(-0.26, -0.22, 0.26, 0.22, 1.2)
        with at(p, (0, 0, 0.4600)):
            case = srgb("#d8d2c4", "cloth_plain")
            m = 26

            def cloth(u: np.ndarray, v: np.ndarray) -> np.ndarray:
                x, y = (u - 0.5) * 0.63, (v - 0.5) * 0.55
                over_x, over_y = np.clip(np.abs(x) - 0.270, 0, 1), np.clip(np.abs(y) - 0.230, 0, 1)
                z_ = 0.0045 + 0.0022 * np.sin(x * 34 + 2 * np.sin(y * 21)) * np.sin(y * 27) - (over_x + over_y) * 2.4 + 0.006 * np.sin(x * 60) * (over_y > 0) + 0.006 * np.sin(y * 60) * (over_x > 0)
                return np.c_[np.clip(x, -0.272, 0.272) + 0.10 * np.sign(x) * over_x, np.clip(y, -0.232, 0.232) + 0.10 * np.sign(y) * over_y, z_]
            p.grid(cloth, m, m, "cloth_plain", case)
        with at(p, (0.0, 0.015, 0.4655)):
            tree(a, "living", np.random.default_rng(24), h=0.70, r=0.25, fronds=52, lights="multi", minis=30, c7=0, balls=11, tinsel=0, skirt="", stand=0.06, seen=-100, lean=3.0, odd=False, dyes=("#d9b04a", "#d9b04a", "#a81418", "#c9c8c0"), string=20)
        for x, y, yaw, w, d, h, t, r in ((-0.165, -0.105, 14, 0.15, 0.11, 0.055, "#a9382e", "#e2dac6"), (0.17, -0.125, -20, 0.12, 0.09, 0.075, "#d8cda8", "#a9382e")):
            with at(p, (x, y, 0.4685), yaw):
                soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.004, "paper", srgb(t, "paper"), "b")
                c = srgb(r, "cloth_plain")
                for b in ((-0.006, -d / 2 - 0.0008, 0.0006, 0.006, d / 2 + 0.0008, h + 0.0009), (-w / 2 - 0.0008, -0.006, 0.0006, w / 2 + 0.0008, 0.006, h + 0.0013)):
                    p.box(b[:3], b[3:], "cloth_plain", c, skip="b")
                for k in range(4):
                    g = k * math.pi / 2 + 0.7
                    e = np.array([math.cos(g), math.sin(g), 0])
                    o = np.array([-e[1], e[0], 0])
                    top = np.array([0, 0, h + 0.0015])
                    q = np.array([top + e * u + np.array([0, 0, 1]) * v for u, v in ((0, 0), (0.014, 0.012), (0.027, 0.014), (0.030, 0.006), (0.016, 0.001), (0, 0.001))])
                    v_ = np.vstack([q - o * 0.005, q + o * 0.005])
                    f = [(i, i + 1, 7 + i, 6 + i) for i in range(5)]
                    p.add(v_, f, "cloth_plain", c, smooth=True)
                    p.add(v_, [r_[::-1] for r_ in f], "cloth_plain", dim(c, 0.8), smooth=True)
    with at(p, (5.36, FRONT - 0.92, 0), 24):  # the soft one, on the floor, tied with wool: it has ears
        from things import puff
        puff(p, (-0.15, -0.10, 0.0), (0.15, 0.10, 0.13), 0.06, "paper", hue("#cda244", "paper"), 0.014, 4, wob=0.012, seed=9)
        cable(p, [(-0.152, 0.0, 0.02), (-0.15, 0.0, 0.10), (-0.08, 0.0, 0.147), (0.0, 0.0, 0.1535), (0.08, 0.0, 0.147), (0.15, 0.0, 0.10), (0.152, 0.0, 0.02)], 0.0026, IVORY, 6, 5, "wool")
        cable(p, [(0.0, -0.104, 0.02), (0.0, -0.108, 0.09), (0.0, -0.06, 0.143), (0.0, 0.0, 0.156), (0.0, 0.06, 0.143), (0.0, 0.108, 0.09), (0.0, 0.104, 0.02)], 0.0026, IVORY, 6, 5, "wool")
        for s in (-1, 1):
            cable(p, [(0, 0, 0.158), (s * 0.025, 0.012, 0.180), (s * 0.045, 0.0, 0.172), (s * 0.028, -0.012, 0.160), (0, 0, 0.158)], 0.0024, IVORY, 6, 5, "wool")
            cable(p, [(0, 0, 0.158), (s * 0.03, -0.03, 0.158), (s * 0.055, -0.052, 0.150)], 0.0024, IVORY, 6, 4, "wool")
    lead(p, "N", 5.90, FRONT, [(5.915, FRONT - 0.03, 0.40), (5.90, FRONT - 0.13, 0.462), (5.87, FRONT - 0.36, 0.475)], hue="#1f3a26")


def wedding_lamp(a: Asset) -> None:
    """A brass lamp for a table there is not: it stands on a box by the wall, its shade still in its cellophane. The box he wrote on, and she corrected."""
    p = a.near
    with at(p, (2.02, FRONT - 0.34, 0), 6):
        moving_box(p, 0.50, 0.44, 0.40, "KITCHEN", ("NO. LAMPS, HIS SWEATERS, ONE LADLE", "(LADLE FOUND)"), 13)
        a.solid_box(-0.25, -0.22, 0.25, 0.22, 1.1)
        with at(p, (0.02, 0.0, 0.3985)):
            p.lathe(rounded([(0.078, 0.0), (0.080, 0.008), (0.066, 0.018), (0.028, 0.030), (0.014, 0.052), (0.020, 0.082), (0.036, 0.120), (0.040, 0.155), (0.030, 0.200), (0.013, 0.236), (0.011, 0.262), (0.017, 0.270), (0.010, 0.280), (0.009, 0.312)], 1), "chrome", 28, tint=BRASS)
            z0, r0, r1, tall = 0.300, 0.178, 0.112, 0.225
            n, m = 40, 7
            t = np.arange(n + 1) / n * 2 * math.pi
            s = np.linspace(0, 1, m)
            hot = np.exp(-(((s - 0.34) / 0.42) ** 2))
            ring = lambda r, z: np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, z)]
            v = np.vstack([ring(r0 + (r1 - r0) * q, z0 + tall * q) for q in s])
            f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m - 1) for i in range(n)]
            e = np.repeat(np.c_[np.ones(m), 0.50 + 0.10 * hot, 0.17 + 0.09 * hot, 0.07 + 0.17 * hot], n + 1, 0)
            p.add(v, f, "lit", e, smooth=True)
            p.add(v * (0.985, 0.985, 1), [q[::-1] for q in f], "lit", e * (1, 1.05, 1.1, 1.25), smooth=True)
            for r, z in ((r0, z0), (r1, z0 + tall)):
                p.tube(ring(r, z), 0.0026, "cloth_plain", 5, srgb("#d8cca8", "cloth_plain"), caps=False)
            light_bulb(p, (0, 0, z0 + 0.075), 5, 0.029, down=False, sides=18)
            for q in np.arange(3) * 2 * math.pi / 3:  # what the shade sits on
                p.tube([(0.010 * math.cos(q), 0.010 * math.sin(q), z0 + tall - 0.03), (r1 * math.cos(q), r1 * math.sin(q), z0 + tall - 0.003)], 0.0016, "metal", 6, BRASS, caps=False)
            p.tube([(0, 0, z0 + 0.11), (0, 0, z0 + tall - 0.03)], 0.002, "metal", 6, BRASS, caps=False)
            # The cellophane, gathered on top with a bow of its own
            film(p, lambda u, v: np.c_[((r0 + 0.006) * (1 - v) + (r1 + 0.006) * v + 0.003 * np.sin(u * 44 + v * 5)) * np.cos(u * 2 * math.pi), ((r0 + 0.006) * (1 - v) + (r1 + 0.006) * v + 0.003 * np.sin(u * 44 + v * 5)) * np.sin(u * 2 * math.pi), z0 - 0.01 + v * (tall + 0.018)], 48, 4)
            a.lamp("table", (0, 0, z0 + 0.09), 0.17, size=0.045, room="living")
            tag = np.array([(r0 + 0.002) * math.cos(-1.9), (r0 + 0.002) * math.sin(-1.9), z0 - 0.002])
            p.tube([tag, tag - (0, 0, 0.03)], 0.0007, "cloth_plain", 4, IVORY, caps=False)
            with at(p, tag - (0, 0, 0.055), -19):
                quad(p, -0.017, -0.026, 0.017, 0.026, "paper", PAGE)
                with at(p, yaw=180):
                    quad(p, -0.017, -0.026, 0.017, 0.026, "paper", dim(PAGE, 0.9))
    lead(p, "N", 3.12, FRONT, [(3.10, FRONT - 0.035, 0.20), (3.02, FRONT - 0.05, 0.03), (2.88, FRONT - 0.06, 0.0045), (2.52, FRONT - 0.055, 0.0045), (2.34, FRONT - 0.045, 0.10), (2.24, FRONT - 0.045, 0.34), (2.14, FRONT - 0.13, 0.405), (2.07, FRONT - 0.265, 0.4035)], lower=False, hue="#a9884a")


def on_the_wall(p: Mesh) -> None:
    """Three tries of paint, and nobody has given in; next year's calendar, already in June; the wedding, leaning under the nail it is meant for."""
    for i, (dye, tall) in enumerate((("#e2ca88", 0.36), ("#d4b0a6", 0.33), ("#a6b8c4", 0.35))):
        with on(p, "N", 2.46 + 0.36 * i, FRONT, 1.56):
            own = np.random.default_rng(i + 40)
            t = srgb(dye, "plaster")
            for k in range(6):  # strokes of a brush beside each other
                x0 = -0.15 + 0.05 * k + own.uniform(-0.004, 0.004)
                a, b = -tall / 2 + own.uniform(-0.02, 0.025), tall / 2 + own.uniform(-0.03, 0.02)
                n = 9
                z = np.linspace(a, b, n)
                w = 0.027 + 0.0025 * np.sin(z * 40 + k)
                w[0], w[-1] = 0.012, 0.014
                shade = 1 + 0.05 * np.sin(z * 25 + k * 2) + 0.03 * (-1) ** k
                c = np.r_[np.outer(shade, t[:3]), np.outer(shade * 0.97, t[:3])]
                p.add(np.r_[np.c_[x0 - w, np.full(n, -0.0011 - 0.0001 * (k % 3)), z], np.c_[x0 + w, np.full(n, -0.0011 - 0.0001 * (k % 3)), z]], [(j, n + j, n + j + 1, j + 1) for j in range(n - 1)], "plaster", np.c_[np.clip(c, 0, 1), np.zeros(2 * n)], smooth=True)
            hers(p, ("HERS", "MOM'S", "HIS")[i], -0.045, -tall / 2 - 0.055, 0.018, -0.0014, i)
    with on(p, "N", 4.05, FRONT, 0), at(p, (0.92, -0.075, 0.002), -2, pitch=-7.5), at(p, (0, 0, 0.305)):  # on the floor, below the pale oblong
        framed(p, "snaps", "church", 0.50, 0.61, "chrome", srgb("#a98d4e", "chrome"), 0.022, 0.055)
    with on(p, "W", -0.95, 2.86, 1.47):
        calendar(p)


def calendar(p: Mesh) -> None:
    """From the savings bank, for the year that has not begun, already turned to June; somebody has gone round a day until the paper gave way."""
    w, h = 0.255, 0.40
    pen, thin, ring = Pen(upright(-0.0052)), Pen(upright(-0.0049)), Pen(upright(-0.0056))
    p.box((-w / 2, -0.0045, -h / 2), (w / 2, 0, h / 2), "paper", PAGE, skip="k")
    from prints import hang
    with at(p, (0, 0, h / 4 + 0.004)):
        hang(p, "prints", "cottage", w - 0.018, h / 2 - 0.022, -0.0052)
    p.box((-w / 2, -0.0062, h / 2 - 0.006), (w / 2, 0, h / 2 + 0.005), "metal", IRON)
    p.tube([(0, -0.003, h / 2 + 0.003), (0, -0.004, h / 2 + 0.016)], 0.0016, "metal", 8, NICKEL)
    e = pen.word("JUNE 1997", 0, 0, 1e-6)
    pen.v.clear()
    pen.word("JUNE", -0.106, -0.030, 0.020, 0.0030, 0)
    pen.word("1997", 0.052, -0.028, 0.014, 0.0020, 0)
    cw, ch = (w - 0.03) / 7, 0.0245
    x0, z0 = -w / 2 + 0.015, -0.048
    for i in range(7):
        pen.word("SMTWTFS"[i], x0 + cw * i + 0.010, z0 + 0.003, 0.0065, 0.0009, 0)
    for j in range(7):
        thin.line([(x0, z0 - ch * j * 0.98), (x0 + 7 * cw, z0 - ch * j * 0.98)], 0.0006) if j < 6 else None
    for i in range(8):
        thin.line([(x0 + cw * i, z0), (x0 + cw * i, z0 - ch * 4.9)], 0.0006)
    for d in range(1, 31):  # the first of June 1997 was a Sunday
        i, j = (d - 1) % 7, (d - 1) // 7
        pen.word(str(d), x0 + cw * i + 0.004, z0 - ch * 0.98 * j - 0.0115, 0.0072, 0.0011, 0)
    i, j = (19 - 1) % 7, (19 - 1) // 7
    c = (x0 + cw * (i + 0.42), z0 - ch * 0.98 * (j + 0.36))
    q = np.linspace(0, 6 * math.pi + 1, 64)
    r = 0.0135 + 0.0009 * np.sin(q * 0.83)
    ring.line([(c[0] + a * 1.12 * math.cos(b), c[1] + a * 0.86 * math.sin(b)) for a, b in zip(r, q, strict=True)], 0.0011)
    thin.into(p, srgb("#a8a294", "paper"))
    layered(p, pen, srgb("#3a3432", "paper"))
    layered(p, ring, srgb("#b8322a", "paper"))
    del e


def candolier(a: Asset, x: float, y: float, z: float, yaw: float, string: int) -> None:
    """Three electric candles on a stepped foot of ivory plastic, as every window had them: theirs came with the house, like the hooks."""
    p = a.near
    ivory = srgb("#ddd2b4", "plastic")
    with at(p, (x, y, z), yaw):
        soft(p, (-0.125, -0.024, 0), (0.125, 0.024, 0.014), 0.005, "plastic", ivory, "b")
        soft(p, (-0.052, -0.021, 0.012), (0.052, 0.021, 0.046), 0.005, "plastic", ivory, "b")
        for k, dx in enumerate((-0.088, 0.0, 0.088)):
            lo = 0.014 if dx else 0.046
            tall = 0.10
            drip = [(0.0165, lo - 0.001), (0.0165, lo + 0.004), (0.0125, lo + 0.010), (0.0112, lo + 0.018), (0.0112, lo + tall - 0.018), (0.0128, lo + tall - 0.010), (0.0122, lo + tall - 0.002), (0.0095, lo + tall)]
            p.lathe(drip, "plastic", 15, (dx, 0, 0), ivory)
            for q, long in ((0.6 + k, 0.030), (3.3 + k * 1.7, 0.045), (5.0 + k, 0.020)):  # wax that never was
                c = np.array([0.0112 * math.cos(q), 0.0112 * math.sin(q), 0])
                p.tube([c + (dx, 0, lo + tall - 0.012), c * 1.06 + (dx, 0, lo + tall - 0.012 - long * 0.7), c * 1.10 + (dx, 0, lo + tall - 0.012 - long)], [0.0016, 0.0019, 0.0026], "plastic", 7, ivory)
            p.lathe([(0.0088, 0), (0.0088, 0.006)], "chrome", 14, (dx, 0, lo + tall - 0.001), BRASS)
            a.bulb("candle", "white", (dx, 0, lo + tall + 0.004), (0, 0, 1), string=string + k)


def in_the_bay(a: Asset) -> None:
    """Fourteen brown rings of flower pots on the deep board, old and new over each other, a cleaner field where the last stood. In one of them a jam jar with a cutting that has made three white roots."""
    p = a.near
    h = HOLES["w_bay"]
    z = h.z0 + 0.003
    _, sides = bay_plan()
    rng = np.random.default_rng(14)
    spots = [(3.02, -0.10), (3.28, -0.26), (3.30, -0.08), (3.52, -0.36), (3.60, -0.22), (3.86, -0.35), (4.02, -0.33), (4.16, -0.12), (4.40, -0.34), (4.56, -0.30), (4.60, -0.10), (4.82, -0.27), (4.94, -0.10), (5.10, -0.02)]
    for k, (x, y) in enumerate(spots):
        r = float(rng.choice([0.052, 0.062, 0.075]))
        t = np.linspace(0, 2 * math.pi, 29)
        gap = 0.55 + 0.45 * np.sin(t * 2 + rng.uniform(0, 6)) * np.sin(t * 3 + rng.uniform(0, 6))
        w = 0.0022 + 0.0024 * np.clip(gap, 0, 1)
        dye = np.array(srgb("#9a7a52", "trim")[:3])
        base = np.array(dim(WHITE, 0.97)[:3])
        k_ = np.clip(0.35 + 0.5 * gap, 0.08, 0.8)[:, None]
        ink = base * (1 - k_) + dye * k_
        v = np.vstack([np.c_[x + (r - w) * np.cos(t), y + (r - w) * np.sin(t), np.full(29, z + 0.0006 + 0.00012 * k)], np.c_[x + (r + w) * np.cos(t), y + (r + w) * np.sin(t), np.full(29, z + 0.0006 + 0.00012 * k)]])
        p.add(v, [(i, 29 + i, 30 + i, i + 1) for i in range(28)], "trim", np.c_[np.r_[ink, ink], np.zeros(58)])
    with at(p, (4.02, -0.33, z + 0.0004)):
        cutting(p)
    with at(p, (3.835, 0.075, z + 0.0012), 24), answering(a, "bolt_out", "goes", "fetched", grow=0.0008):
        missing(p)
    a.deed("bay", (2.9, 0.18, 5.2, 1.35))
    a.deed("fetched", (-5.45, 3.2, -2.2, 4.15), after="bay")
    for (o, yaw, long, _, _), string, dx in ((sides[0], 30, 0.02), (sides[2], 34, -0.02)):
        g = math.radians(yaw)
        u, v = long / 2 + dx, 0.135
        candolier(a, o[0] + u * math.cos(g) - v * math.sin(g), o[1] + u * math.sin(g) + v * math.cos(g), z, yaw, string)
    # Their wires: along the foot of the panes, down the wall beside the bay, to a socket each
    ivory = "#cfc6ac"
    lead(p, "S", 2.2, Y0, [(2.235, Y0 + 0.035, 0.12), (2.30, Y0 + 0.02, 0.10), (2.44, Y0 + 0.018, 0.30), (2.517, Y0 + 0.022, 0.515), (2.523, Y0 + 0.055, 0.548), (2.60, Y0 + 0.050, 0.5595), (2.70, Y0 - 0.05, z + 0.0035), (2.88, -0.10, z + 0.0035)], hue=ivory)
    lead(p, "S", 6.2, Y0, [(6.165, Y0 + 0.035, 0.12), (6.05, Y0 + 0.02, 0.05), (5.80, Y0 + 0.018, 0.16), (5.592, Y0 + 0.022, 0.515), (5.585, Y0 + 0.055, 0.548), (5.50, Y0 + 0.050, 0.5595), (5.40, Y0 - 0.05, z + 0.0035), (5.22, -0.10, z + 0.0035)], hue=ivory)


def missing(p: Mesh) -> None:
    """The seventh step of the cot has a question mark, one cup of the muffin tin is empty: here is what was in it. He had it in his hand when he looked at the street, and put it down where he stood."""
    r = 0.0033
    with at(p, (0, 0, 0.0066), 0, 0, 86.8):  # a bolt lies on its head's edge and its tip
        p.lathe([(0.0008, 0.0022), (0.0026, 0.0021), (0.0029, 0.0002), (0.0056, 0.0), (0.0064, 0.0009), (0.0066, 0.0026), (0.0052, 0.0044), (r, 0.0054), (r, 0.034)], "chrome", 18, tint=NICKEL)
        k = 9
        p.lathe([*((r * (1.0 if i % 2 else 0.8), 0.034 + 0.026 * i / (2 * k)) for i in range(2 * k + 1)), (0.0022, 0.0612), (0.0003, 0.0614)], "chrome", 12, tint=dim(NICKEL, 0.8))


def cutting(p: Mesh) -> None:
    """A jam jar, a third full, a stem of the old lady's ivy geranium in it with five leaves, and three roots."""
    r, h = 0.034, 0.105
    p.clear([(0.0005, 0.0), (r * 0.92, 0.0008), (r, 0.006), (r, h * 0.78), (r * 0.80, h * 0.87), (r * 0.80, h), (r * 0.76, h), (r * 0.76, h * 0.87), (r * 0.95, h * 0.77), (r * 0.95, 0.007), (0.0005, 0.005)], 28)
    edge = srgb("#a9bcc4", "glaze")
    p.lathe([(r * 0.80, h - 0.0008), (r * 0.812, h), (r * 0.76, h + 0.0006)], "glaze", 28, tint=edge)
    for z in (h * 0.90, h * 0.945):  # its thread
        p.lathe([(r * 0.80, z - 0.0012), (r * 0.825, z), (r * 0.80, z + 0.0012)], "glaze", 28, tint=dim(edge, 0.8))
    w = 0.046
    p.lathe([(r * 0.948, w - 0.0004), (r * 0.93, w + 0.0004), (r * 0.90, w - 0.0002)], "glaze", 28, tint=edge)
    p.clear([(r * 0.948, w), (0.0005, w - 0.0004)], 28)
    green, pale = srgb("#5d7a3e", "cloth_plain"), srgb("#d8d6c0", "cloth_plain")
    stem = bend([(0.010, 0.006, 0.016), (0.004, 0.002, 0.05), (-0.008, -0.004, 0.10), (-0.016, 0.002, 0.15), (-0.012, 0.012, 0.195), (0.004, 0.018, 0.232)], 4)
    p.tube(stem, np.linspace(0.0031, 0.0014, len(stem)), "cloth_plain", 9, green)
    for i, (dx, dy, long) in enumerate(((0.012, 0.004, 0.030), (-0.010, 0.010, 0.026), (0.002, -0.014, 0.034))):
        a = np.array([0.0088, 0.005, 0.020 + 0.004 * i])
        p.tube(bend([a, a + (dx * 0.6, dy * 0.6, -0.003), a + (dx, dy, -0.006), a + (dx * 1.2 - 0.02 * long, dy * 1.1, -0.0095)], 3), np.linspace(0.0008, 0.0003, 10), "cloth_plain", 5, pale)
    for i, (s, yaw, tip, size) in enumerate(((0.45, 30, 38, 0.030), (0.60, 200, 30, 0.034), (0.74, 110, 44, 0.030), (0.86, 300, 40, 0.026), (0.99, 60, 62, 0.018))):
        c = stem[int(s * (len(stem) - 1))]
        g, k = math.radians(yaw), math.radians(tip)
        out = np.array([math.cos(g) * math.cos(k), math.sin(g) * math.cos(k), math.sin(k)])
        foot = c + out * size * 1.0
        p.tube([c, c + out * size * 0.5 + (0, 0, 0.004), foot], [0.0013, 0.0010, 0.0010], "cloth_plain", 6, green, caps=False)
        side = np.cross(out, (0, 0, 1))
        side /= np.linalg.norm(side)
        up = np.cross(side, out)
        ahead = np.array([math.cos(g), math.sin(g), -0.1])
        n = 20
        t = np.linspace(-math.pi * 0.90, math.pi * 0.90, n)
        rr = size * (0.92 + 0.13 * np.cos(5 * t)) * np.interp(np.abs(t), (0, 2.2, 2.9), (1.0, 0.92, 0.72))
        edge_ = np.array([foot + ahead * (q * math.cos(w_) + size * 0.25) + side * q * math.sin(w_) + up * (0.004 + 0.12 * q * abs(math.sin(w_ * 2.5)) - 0.15 * q) for q, w_ in zip(rr, t, strict=True)])
        half = foot + (edge_ - foot) * 0.55 + up * 0.0032
        v = np.vstack([foot[None], half, edge_])
        f = [*((0, 1 + j, 2 + j) for j in range(n - 1)), *((1 + j, 1 + n + j, 2 + n + j, 2 + j) for j in range(n - 1))]
        way = np.cross(v[2] - v[0], v[8] - v[0])[2] > 0
        f = [q if way else q[::-1] for q in f]
        tone = np.array([dim(green, 0.72), *([dim(green, 1.0)] * n), *([dim(green, 1.28)] * n)]) * (0.9 + 0.06 * i)
        p.add(v, f, "cloth_plain", tone, smooth=True)
        p.add(v - up * 0.0005, [q[::-1] for q in f], "cloth_plain", tone * 0.75, smooth=True)


def side_curtain(p: Mesh) -> None:
    """The small high window over the carport: the shade the old couple left, down by a hand; its ring, crocheted."""
    h = HOLES["w_right"]
    with on(p, "E", X1, (h.a + h.b) / 2):
        w, z1, low = (h.b - h.a) / 2 - 0.006, h.z1 - 0.004, h.z1 - 0.24
        y = 0.052
        cloth_ = srgb("#d8caa2", "curtain")
        t = np.linspace(0, 2 * math.pi, 17)
        p.tube([(-w, y, z1 - 0.018), (w, y, z1 - 0.018)], 0.0155, "curtain", 16, cloth_)
        for s in (-1, 1):
            p.bevel_box((s * w - 0.004, y - 0.016, z1 - 0.034), (s * w + 0.004, y + 0.016, z1 + 0.002), 0.002, "metal", NICKEL)
        for q, turn in ((y - 0.0150, 1), (y - 0.0142, -1)):
            p.poly([(-w + 0.008, q, low), (w - 0.008, q, low), (w - 0.008, q, z1 - 0.018), (-w + 0.008, q, z1 - 0.018)][::turn], "curtain", cloth_)
        p.bevel_box((-w + 0.007, y - 0.0195, low - 0.012), (w - 0.007, y - 0.0105, low + 0.012), 0.003, "curtain", dim(cloth_, 0.9))
        p.tube([(0, y - 0.020, low), (0.001, y - 0.022, low - 0.055)], 0.0011, "cloth_plain", 5, IVORY, caps=False)
        p.tube([(0.001 + 0.012 * math.cos(q), y - 0.022, low - 0.068 + 0.0125 * math.sin(q)) for q in t], 0.0026, "cloth_plain", 5, IVORY, caps=False)


def living(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with before_the_fire(p):
        taped_sofa(p)
        seats(a)
    the_log(a)
    borrowed(a)
    the_day(p)
    little_tree(a)
    wedding_lamp(a)
    on_the_wall(p)
    in_the_bay(a)
    side_curtain(p)
    with at(p, (6.28, 0.62, 0), 197):  # one more box, open, and nothing in it but its paper: it was the last of the books
        carton(p, 0.46, 0.34, 0.34, CARD, 0.30, flaps=(128, 112, 96, 140))
        with at(p, (0, -0.1725, 0.20)):
            his(p, "BOOKS 2", -0.17, 0, 0.055, -0.0006, 5)
        a.solid_box(-0.23, -0.17, 0.23, 0.17, 0.46)
        for s, long in ((-1, 0.46), (1, 0.46)):  # tape that let go
            p.poly([(-long / 2, s * 0.172, 0.335), (-long / 2, s * 0.172, 0.29), (-long / 2 - 0.0008, s * 0.12, 0.29), (-long / 2 - 0.0008, s * 0.12, 0.335)][:: -s], "plastic", srgb("#c4a06c", "plastic"))
    woven(p, first)


# --- The hall
def height_chart(p: Mesh) -> None:
    """On the one frame they left as it was: two columns of pencil lines, a short date by each. K on the left board and D on the right; D passes K in 1971. The last are over one's head."""
    h = HOLES["nursery"]
    x, m, half = h.hi, (h.a + h.b) / 2, (h.b - h.a) / 2
    rows = {"K": ((59, 0.88), (60, 0.96), (61, 1.03), (62, 1.10), (63, 1.16), (64, 1.215), (66, 1.33), (67, 1.39), (69, 1.51), (70, 1.555), (72, 1.60)),
            "D": ((61, 0.79), (62, 0.88), (63, 0.95), (64, 1.02), (65, 1.075), (66, 1.13), (68, 1.25), (69, 1.31), (70, 1.39), (71, 1.49), (72, 1.60), (73, 1.70), (74, 1.76))}
    with on(p, "W", x, m):
        for s, name in ((-1, "K"), (1, "D")):
            c = s * (half + 0.030)
            pen = Pen(upright(-0.0172))
            pen.word(name, c - 0.014, 1.875 if name == "D" else 1.715, 0.040, 0.0052, 0.05, 3)
            for i, (year, z) in enumerate(rows[name]):
                pen.line([(c - 0.0255, z), (c + 0.0255, z + 0.0008 * math.sin(i * 2.1))], 0.0026)
                pen.word(f"'{year}", c - 0.022, z + 0.0050, 0.0150, 0.0018, 0.08, i)
            layered(p, pen, srgb("#1f1e22", "paper"), way=(0, -0.5, 0))


def third(a: Asset) -> None:
    """Whoever comes past that frame again finds one line more, on K's side, no higher than a knee, in blue: no letter by it, no year, only what they have beside step seven."""
    h = HOLES["nursery"]
    p, c = a.near, -((h.b - h.a) / 2 + 0.030)
    with answering(a, "third", "comes", "begun", grow=0.0004), on(p, "W", h.hi, (h.a + h.b) / 2):
        pen = Pen(upright(-0.0180))
        pen.line([(c - 0.0255, 0.505), (c + 0.0255, 0.507)], 0.0046)
        q = [(0.000, 0.026), (0.003, 0.034), (0.011, 0.037), (0.018, 0.031), (0.017, 0.023), (0.010, 0.017), (0.009, 0.011)]
        pen.line([(c - 0.0125 + 1.4 * x, 0.513 + 1.4 * z) for x, z in q], 0.0046)
        pen.line([(c + 0.0000, 0.5205), (c + 0.0003, 0.5160)], 0.0052)
        layered(p, pen, srgb("#0f1730", "paper"), way=(0, -0.5, 0))  # by the night light her blue was as bright as the wood


def night_light(a: Asset) -> None:
    """Theirs, a dollar at the drugstore, put in the first evening for the way to the bath: a shell of milky plastic over a bulb as large as a thumbnail. It shines up the one frame that has something on it."""
    p = a.near
    with on(p, "S", -5.06, 3.20, 0.30):
        outlet_ = srgb("#cfc4a4", "plastic")
        p.bevel_box((-0.035, -0.006, -0.057), (0.035, 0.001, 0.057), 0.0022, "plastic", outlet_)
        soft(p, (-0.016, -0.032, -0.006), (0.016, -0.006, 0.030), 0.004, "plastic", srgb("#dedace", "plastic"))
        n, m = 26, 9
        u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(0, 1, m + 1))
        t = u * 1.25
        r = 0.041 * np.sin(np.clip(0.30 + v * 0.95, 0, 1.4)) * (1 + 0.045 * np.cos(u * 26))
        q = np.stack([r * np.sin(t), -0.036 - 0.024 * np.sin(v * 2.2) * np.cos(t * 0.9), 0.020 + r * np.cos(t) * 1.5 - 0.012 * (1 - v)], -1).reshape(-1, 3)
        k = n + 1
        f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(m) for i in range(n)]
        glow_ = np.clip(1.1 - v.ravel() * 0.8, 0.2, 1) * (0.9 + 0.1 * np.cos(u.ravel() * 26))
        for turn in (1, -1):
            p.add(q + (0, 0.0006 * (turn < 0), 0), [g[::turn] for g in f], "lit", np.c_[np.ones(len(q)), 0.62 + 0.06 * glow_, 0.28 + 0.08 * glow_, 0.14 * glow_], smooth=True)
        a.lamp("table", (0, -0.095, 0.100), 0.055, (1, 0.52, 0.18), size=0.03, room="hall")


def telephone(p: Mesh) -> None:
    """Theirs: a cheap one of push buttons, in the hollow made for a black one with a dial. Its cord is forty feet long and lies under the board in loops."""
    h = HOLES["phone"]
    m, z = (h.a + h.b) / 2, h.z0
    bone, grey = srgb("#cfc8b4", "plastic"), srgb("#8d897c", "plastic")
    with on(p, "N", m, FRONT, z), at(p, (0.005, -0.014, 0), 5):
        w, d = 0.094, 0.082
        prof = [(-d, 0.004), (-d, 0.022), (d * 0.75, 0.056), (d, 0.052), (d, 0.004)]
        ring = lambda g, lift: np.array([(sx * (w - g), y * (1 - g / d * 0.6), zz + lift * (0.2 if zz < 0.01 else 1)) for sx in (1,) for y, zz in prof])
        v = np.vstack([ring(0.004, 0.002) * (1, 1, 1), ring(0.0, 0.0), ring(0.0, 0.0) * (-1, 1, 1), ring(0.004, 0.002) * (-1, 1, 1)])
        n = len(prof)
        p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)], "plastic", bone, smooth=False)
        p.poly([tuple(q) for q in v[:n][::-1]], "plastic", bone)
        p.poly([tuple(q) for q in v[3 * n :]], "plastic", bone)
        slope = math.degrees(math.atan2(0.034, d * 1.75))
        with at(p, (0, -d, 0.022), pitch=slope):
            for i in range(12):
                x, y = -0.026 + 0.026 * (i % 3) + 0.020, 0.112 - 0.024 * (i // 3)
                p.bevel_box((x - 0.0085, y - 0.0065, 0.002), (x + 0.0085, y + 0.0065, 0.0075), 0.0022, "plastic", srgb("#e6e0ce", "plastic"))
                pen = Pen(lying_flat(0.0079))
                pen.word("123456789*0*"[i], x - 0.0024, y - 0.0032, 0.0062, 0.0009, 0)
                pen.into(p, srgb("#3a3a3c", "paper"))
            p.poly([(0.0, 0.018, 0.0023), (0.060, 0.018, 0.0023), (0.060, 0.030, 0.0023), (0.0, 0.030, 0.0023)], "paper", PAGE)
            with at(p, (-0.056, 0.074, 0.018), 90):  # the receiver, in its bed along the left side
                q = bend([(-0.088, 0, 0.010), (-0.074, 0, 0.018), (-0.03, 0, 0.026), (0.03, 0, 0.026), (0.074, 0, 0.018), (0.088, 0, 0.010)], 4)
                k = np.interp(np.linspace(0, 1, len(q)), (0, 0.12, 0.3, 0.7, 0.88, 1), (0.012, 0.0165, 0.0135, 0.0135, 0.0165, 0.012))
                p.tube(q, k, "plastic", 18, bone)
                for s in (-1, 1):
                    p.lathe([(0.021, -0.014), (0.0235, -0.010), (0.0235, 0.004), (0.017, 0.013)], "plastic", 24, (s * 0.073, 0, 0.004), bone)
                    disc(p, (s * 0.073, 0, 0.0132), 0.016, "plastic", grey, 20)
        cable(p, [(-0.056, -0.088, 0.016), (-0.06, -0.103, 0.006), (-0.075, -0.115, -0.02), (-0.09, -0.112, -0.10), (-0.07, -0.108, -0.17), (-0.05, -0.105, -0.10), (-0.055, -0.095, -0.0225)], 0.0024, grey, 8, 5)
        cable(p, [(0.06, 0.080, 0.012), (0.105, 0.050, 0.004), (0.142, -0.06, 0.006), (0.148, -0.112, -0.025), (0.13, -0.036, -0.10), (0.10, 0.004, -0.40), (0.07, 0.006, -0.88), (0.10, 0.003, -1.005), (0.30, 0.0, -1.014), (0.8, 0.0, -1.0145)], 0.0022, grey, 7, 5)
        for k in range(5):  # the rest of the forty feet
            t = np.linspace(0, 2 * math.pi, 19)
            r = 0.075 + 0.006 * math.sin(k * 2.3)
            p.tube(np.c_[-0.045 + 0.012 * math.sin(k * 1.7) + r * 1.15 * np.cos(t), -0.055 + r * 0.55 * np.sin(t), -z + 0.0035 + 0.0045 * k + 0.0015 * np.sin(2 * t + k)], 0.0022, "plastic", 5, grey, caps=False)
    with on(p, "N", h.b + 0.135, FRONT, 1.26), at(p, roll=1.6):  # her list, and his line at the foot of it
        quad(p, -0.052, -0.076, 0.052, 0.076, "paper", PAGE, -0.0012)
        hers(p, "MOM", -0.042, 0.052, 0.0095, -0.0016, 1)
        hers(p, "555 0142", -0.030, 0.036, 0.0085, -0.0016, 2)
        hers(p, "DR. HALE", -0.042, 0.014, 0.0095, -0.0016, 3)
        hers(p, "555 0117", -0.030, -0.002, 0.0085, -0.0016, 4)
        hers(p, "WORK (HIM)", -0.042, -0.024, 0.0095, -0.0016, 5)
        hers(p, "555 0188", -0.030, -0.040, 0.0085, -0.0016, 6)
        his(p, "PIZZA 0109", -0.042, -0.064, 0.0105, -0.0016, 7)
        with at(p, (0, 0, 0.076)):
            quad(p, -0.020, -0.010, 0.020, 0.012, "paper", BLUETAPE, -0.002)


def hall(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    height_chart(p)
    third(a)
    night_light(a)
    telephone(p)
    a.deed("passed", (-5.42, 3.2, -4.55, 4.15))
    for box in ((-0.9, 0.3, 6.6, 3.1), (0.7, 4.4, 6.6, 7.5), (-2.4, 4.4, 0.4, 7.5), (-8.4, 4.5, -4.4, 7.5), (-4.1, 4.4, -2.7, 7.5)):
        a.deed("begun", box, after="passed")
    woven(p, first)


__all__ = ["BLACKPEN", "BLUEPEN", "CEIL", "FLOOR", "X0", "Sequence", "candolier", "entry", "hall", "living", "loops", "oblong", "raise_"]
