"""What her film has taken out of this house, and the marks it left: the poster opposite the front door, the cross on the carpet, the little man who is up to something, blue from the tub to the yard, foil with holes in it.
What it was all for stands behind the house (tools/backs/by_ladder.py): two bed sheets for a sky, a paper lantern for an Earth, a top hat, a ladder. World axes of the plan, floor at 0.
The little man never moves while one is there: Asset.deed and Asset.piece, docs/DEEDS.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from forms import bend, loops, raise_
from girl import sheet, snowman
from kit import Asset, Mesh, srgb
from kitchen import cutter
from layout import CEIL, FLOOR
from living import drift
from small import blob, flatly, ink, smoothed, write
from things import at, ball, dim, disc, level, patch, quad, star, star_points
from walls import CARPET, on

DYE = "#4f8cf0"
"""Of the packet, and of everything it got on. Much paler than the dye itself: lamps of 1996 have hardly any blue in them, and on tape the true one was black."""
NIGHT, SNOW, COAL, MOON = "#1f3486", "#f2f0ea", "#28242a", "#edc93c"
TALL = 1.45
"""Of the little man, against the ones on her stage: seventeen centimetres with his hat."""


class Painted:
    """Poster paint on paper, upright, facing -y: shapes in a few layers, half a millimetre apart, whoever comes later on top."""

    def __init__(self, p: Mesh, step: float = 0.0005) -> None:
        self.p, self.step, self.level = p, step, 1

    def up(self) -> None:
        self.level += 1

    def shape(self, points: Sequence[Sequence[float]] | np.ndarray, dye: str, k: float = 1.0) -> None:
        self.p.poly([(float(x), -self.step * self.level, float(z)) for x, z in points], "paper", dim(ink(dye), k))

    def spot(self, x: float, z: float, r: float, dye: str, seed: int = 0, squash: float = 1.0, k: float = 1.0) -> None:
        self.shape(blob(x, z, r, seed, 18 if r > 0.012 else 10, squash), dye, k)

    def line(self, a: Sequence[float], b: Sequence[float], dye: str, pen: float, k: float = 1.0) -> None:
        """One stroke, fatter where the brush was set down."""
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        n = np.array([-d[1], d[0]]) * pen / 2
        self.shape([a - d * pen * 0.3, a - n, (a + b) / 2 - n * 0.9, b - n * 0.6, b + d * pen * 0.2, b + n * 0.6, (a + b) / 2 + n * 0.9, a + n], dye, k)

    def star(self, x: float, z: float, r: float, dye: str, turn: float = 0) -> None:
        self.shape([(x + u, z + v) for u, v in star_points(r, 5, 0.42, math.pi / 2 + turn)], dye)


def painted_man(q: Painted, x: float, z: float, s: float, *, behind: bool = False, up: float = 0.9) -> None:
    """Her snowman, `s` tall over his feet at x, z: two legs, three balls, a hat, one arm up. Takes three layers."""
    for k, lift in ((-1, 0.0), (1, 0.05 * s)):
        q.line((x + k * 0.055 * s, z + 0.24 * s), (x + k * 0.075 * s, z + lift), COAL, 0.036 * s)
        q.line((x + k * 0.075 * s, z + lift), (x + k * 0.075 * s + 0.07 * s, z + lift), "#2c50a8", 0.05 * s)
    q.line((x - 0.13 * s, z + 0.52 * s), (x - 0.31 * s, z + 0.44 * s), "#6a4a2c", 0.022 * s)
    q.line((x + 0.13 * s, z + 0.55 * s), (x + 0.30 * s, z + up * s), "#6a4a2c", 0.022 * s)
    q.up()
    for r, c in ((0.19, 0.34), (0.145, 0.58), (0.105, 0.77)):
        q.spot(x + 0.008 * s, z + (c - 0.012) * s, r * 1.05 * s, "#93a2c8", round(c * 90))
    q.up()
    for r, c in ((0.185, 0.34), (0.14, 0.58), (0.10, 0.77)):
        q.spot(x, z + c * s, r * s, SNOW, round(c * 90))
    q.up()
    q.line((x - 0.13 * s, z + 0.85 * s), (x + 0.13 * s, z + 0.85 * s), COAL, 0.026 * s)
    q.shape([(x - 0.075 * s, z + 0.85 * s), (x + 0.078 * s, z + 0.85 * s), (x + 0.07 * s, z + 1.0 * s), (x - 0.07 * s, z + 1.0 * s)], COAL)
    if not behind:
        q.shape([(x + 0.01 * s, z + 0.735 * s), (x + 0.17 * s, z + 0.75 * s), (x + 0.01 * s, z + 0.785 * s)], "#e07a20")
        for dx in (-0.045, 0.03):
            q.spot(x + dx * s, z + 0.80 * s, 0.013 * s, COAL, 3)
        for c in (0.62, 0.55, 0.38):
            q.spot(x + 0.005 * s, z + c * s, 0.014 * s, COAL, 5)


def poster(p: Mesh) -> None:
    """Opposite the front door, where nobody can miss it: tonight's film. On the back of wallpaper, in poster paint, four strips of red tape."""
    w, h = 0.47, 0.66
    rng = np.random.default_rng(12)
    back = np.array([(-w / 2, -h / 2 + 0.004), (0.0, -h / 2 - 0.002), (w / 2, -h / 2 + 0.003), (w / 2 + 0.002, 0), (w / 2 - 0.002, h / 2), (0, h / 2 + 0.002), (-w / 2 + 0.003, h / 2 - 0.002), (-w / 2, 0)])
    p.poly([(x, -0.0004, z) for x, z in back], "paper", (0.86, 0.80, 0.68, 0))
    q = Painted(p)
    x0, x1, z0, z1 = -0.198, 0.198, -0.215, 0.295
    edge = lambda n, a, b: np.linspace(a, b, n)
    rim = [(x, z0 + 0.03 + 0.004 * math.sin(x * 60)) for x in edge(9, x0, x1)] + [(x1 + 0.003 * math.sin(z * 50), z) for z in edge(9, z0 + 0.06, z1 - 0.02)] + [(x, z1 + 0.004 * math.sin(x * 47)) for x in edge(9, x1, x0)] + [(x0 + 0.003 * math.sin(z * 44), z) for z in edge(9, z1 - 0.02, z0 + 0.06)]
    q.shape(rim, NIGHT)
    q.up()
    for k in range(17):  # her strokes, wet on wet: they do not quite cover one another
        q.level = 1 + k % 3  # and never level with the one beside it
        z = z0 + 0.10 + 0.0235 * k + float(rng.uniform(-0.006, 0.006))
        a = float(rng.uniform(x0 + 0.012, x0 + 0.10))
        b = a + float(rng.uniform(0.14, 0.26))
        q.line((a, z), (min(b, x1 - 0.012), z + float(rng.uniform(-0.006, 0.010))), ("#2a45a0", "#18286c", "#3454b4")[k % 3], float(rng.uniform(0.014, 0.024)))
    hill = [(x0 - 0.002, z0), (x1 + 0.001, z0 + 0.002), (x1, z0 + 0.068)] + [(x, z0 + 0.075 + 0.016 * math.sin(x * 13 + 1)) for x in edge(9, x1 - 0.02, x0 + 0.02)] + [(x0, z0 + 0.062)]
    q.level = 4
    q.shape(hill, SNOW, 0.96)
    mx, mz, r = 0.075, 0.165, 0.098
    q.shape([(mx + r * (1 + 0.018 * math.sin(3 * t + 1) + 0.012 * math.sin(5 * t)) * math.cos(t), mz + r * (1 + 0.018 * math.sin(3 * t + 1) + 0.012 * math.sin(5 * t)) * math.sin(t)) for t in np.arange(30) / 30 * 2 * math.pi], MOON)
    for x, z, s in ((-0.17, 0.25, 0.014), (-0.095, 0.275, 0.009), (-0.14, 0.18, 0.010), (-0.175, 0.06, 0.013), (-0.115, 0.09, 0.008), (0.165, 0.02, 0.012), (0.10, -0.02, 0.009), (0.155, -0.08, 0.010), (-0.165, -0.05, 0.009), (-0.045, 0.235, 0.008), (0.06, -0.09, 0.008)):
        q.star(x, z, s, "#f0dc88", s * 90)
    q.up()
    for x, z, s in ((-0.035, 0.03, 0.020), (0.036, 0.022, 0.013), (0.012, -0.045, 0.017), (0.05, -0.03, 0.009)):
        q.spot(mx + x, mz + z, s, "#cfa42a", round(s * 900), 0.8)
    # The house, small, one window lit
    q.shape([(0.075, z0 + 0.055), (0.168, z0 + 0.052), (0.166, z0 + 0.102), (0.077, z0 + 0.104)], "#a8483a")
    q.shape([(0.062, z0 + 0.102), (0.182, z0 + 0.099), (0.158, z0 + 0.135), (0.09, z0 + 0.138)], "#5a4038")
    foot, head = np.array([-0.132, z0 + 0.03]), np.array([0.018, 0.108])
    along = (head - foot) / np.linalg.norm(head - foot)
    side = np.array([along[1], -along[0]])
    for s in (-1, 1):  # the ladder, narrower as it goes up: she has looked at how that is
        q.line(foot + side * s * 0.026, head + side * s * 0.0125, "#d08c3c", 0.0095)
    q.up()
    for k in range(13):
        t = (k + 0.6) / 13.2
        c, wide = foot + (head - foot) * t, 0.026 + (0.0125 - 0.026) * t
        q.line(c - side * (wide + 0.004), c + side * (wide + 0.004), "#e0a04c", 0.0085 - 0.003 * t)
    q.shape([(0.093, z0 + 0.066), (0.116, z0 + 0.065), (0.116, z0 + 0.088), (0.093, z0 + 0.088)], "#f6d658")
    q.shape([(0.133, z0 + 0.054), (0.149, z0 + 0.054), (0.149, z0 + 0.088), (0.133, z0 + 0.088)], "#30303c")
    for k in range(6):  # where he has come from
        q.spot(0.055 - 0.030 * k, z0 + 0.046 + (0.010 if k % 2 else 0), 0.0062, "#8898c0", k)
    q.up()
    c = foot + (head - foot) * 0.50
    painted_man(q, float(c[0]) - 0.004, float(c[1]) - 0.062, 0.168, up=0.93)
    # Lamps all round, as at the picture house, every other one on
    q.level = 2
    ring = [(x, z1 + 0.019) for x in edge(12, -0.214, 0.214)] + [(0.214, z) for z in edge(15, z1 - 0.016, z0 + 0.004)] + [(-0.214, z) for z in edge(15, z0 + 0.004, z1 - 0.016)]
    for k, (x, z) in enumerate(ring):
        q.spot(x + 0.0012 * math.sin(k * 5), z + 0.0012 * math.cos(k * 3), 0.0076, "#f0c832" if k % 2 else "#c83a2c", k)
    for t, x, dz in zip("TONIGHT", (-0.186, -0.126, -0.058, 0.0, 0.034, 0.096, 0.158), (0.002, -0.002, 0.003, 0.0, -0.003, 0.002, 0.004), strict=True):
        write(p, t, x, -h / 2 + 0.034 + dz, 0.056, ink("#c02a26"), -0.0012, 0.19, 0.04, rng)
    for x, z, turn in ((-0.226, 0.316, 42), (0.226, 0.318, -45), (-0.225, -0.318, -40), (0.228, -0.316, 47)):
        with at(p, (x, -0.0046, z), roll=turn):
            strip(p, 0.075, 0.026)


def strip(p: Mesh, long: float, wide: float, seed: int = 0) -> None:
    """Red tape as electricians have it, torn off: upright, facing -y."""
    n = 5
    tear = lambda s: [(s * (long / 2 + 0.002 * math.sin(k * 2.6 + seed)), wide * (k / n - 0.5) * s) for k in range(n + 1)]
    p.poly([(x, 0, z) for x, z in tear(1) + tear(-1)], "plastic", srgb("#b8201c", "plastic"))


def cross(p: Mesh) -> None:
    """Where the camera belongs: two strips on the carpet, trodden into its pile. 6 and 7 are done, 8 is not."""
    with flatly(p, 0, 0, 0.0052):
        for turn, y in ((44, 0.0), (-47, -0.0006)):
            with at(p, (0, y, 0), roll=turn):
                strip(p, 0.36, 0.048, turn)
    with flatly(p, 0.02, 0.225, 0.0056):  # a slip of paper before it, held by a bit of the same
        sheet(p, 0.15, 0.062, (0.93, 0.9, 0.8, 0))
        for k, t in enumerate("678"):
            write(p, t, -0.052 + 0.041 * k, -0.017, 0.034, ink("#23306a"), -0.0006, 0.13)
        for k in (0, 1):
            quad(p, -0.058 + 0.041 * k, -0.002, -0.026 + 0.041 * k, 0.0015, "paper", ink("#b02a26"), -0.001)
        with at(p, (0.0, -0.0012, 0.034), roll=3):
            strip(p, 0.05, 0.022, 4)


def clapper(p: Mesh) -> None:
    """Cardboard, blacking, chalk, a brad for its hinge. It lies on its back, its foot toward -y."""
    black, chalk = ink("#1e1d22"), ink("#e8e4d8")
    for y0, y1, turn in ((0.0, 0.17, 0), (0.0, 0.034, 21)):
        with at(p, (-0.12, 0.172 if turn else 0, 0.0005 if not turn else 0.006), turn):
            p.box((0, y0, 0), (0.24, y1, 0.005), "paper", black, skip="b")
            z, (e, f) = 0.0056, ((0.136, 0.17) if not turn else (0.0, 0.034))
            for k in range(5):
                u = 0.012 + 0.046 * k
                s = 0.018 if turn else -0.018
                p.poly([(u + 0.004, e + 0.002, z), (u + 0.026, e + 0.002, z), (u + 0.026 + s * 0.6, f - 0.002, z), (u + 0.004 + s * 0.6, f - 0.002, z)], "paper", chalk)
    for z in (0.09, 0.045):
        level(p, -0.108, z, 0.108, z + 0.0025, 0.0062, "paper", chalk)
    level(p, 0.0, 0.0475, 0.0025, 0.09, 0.0062, "paper", chalk)
    with flatly(p, 0, 0, 0.0064):  # picture 7, take 3
        write(p, "7", -0.075, 0.050, 0.034, chalk, 0, 0.12)
        write(p, "3", 0.040, 0.050, 0.034, chalk, 0, 0.12)
    ball(p, (-0.112, 0.178, 0.012), 0.005, "chrome", srgb("#b08a40", "chrome"), 12, 6)


def little_man(p: Mesh, legs: int) -> None:
    """The one of modelling clay who has got away from the others."""
    snowman(p, TALL, legs)


RUNG = lambda i: (-0.55 - 0.86 + 0.2936 * (0.2 + 0.3 * i), 0.053 + 0.9559 * (0.2 + 0.3 * i) - FLOOR)
"""Of the ladder that leans at the eaves (props' `ladder_leaning` at -3.6, 0.55): how deep into the house's axes and how high over the floor a rung's middle lies."""


def climber(a: Asset) -> None:
    """Sheets six, seven and eight. She stood him on the window sill, close to the lens, so that he and the real ladder outside would be one size: from the cross one still sees it so. Go out of the room and come back: he is on the
    ladder. Go once more, and it is empty."""
    p = a.near
    sill = (-3.235, 0.205, 0.5535)
    with at(p, sill, 163):  # his back to the room
        little_man(p, 1)
    y, z = RUNG(5)
    with at(p, (-3.66, y - 0.004, z + 0.0178), 186):
        little_man(p, -1)
    for k, (dx, dy, r) in enumerate(((-0.012, 0.004, 0.0065), (0.013, -0.004, 0.006), (0.03, 0.012, 0.0035))):  # what he leaves where he stood: a little wet
        p.poly([(sill[0] + u, sill[1] + v, sill[2] + 0.0002) for u, v in blob(dx, dy, r, k, 14)], "plastic", (0.42, 0.42, 0.42, 0))
    living, away = (-4.2, 0.7, -0.75, 3.35), ((-8.8, 3.35, -5.3, 4.3), (-1.8, 6.0, 3.7, 7.42), (-1.6, 8.0, 0.2, 9.4), (1.3, 0.2, 3.7, 2.4))
    a.deed("seen on the sill", living)
    for box in away:
        a.deed("he goes out", box, after="seen on the sill")
    a.deed("seen on the ladder", living, after="he goes out")
    for box in away:
        a.deed("he goes up", box, after="seen on the ladder")
    r = 0.062
    a.piece("man_sill", (sill[0] - r, sill[1] - 0.05, FLOOR + sill[2] + 0.00028), (sill[0] + r, sill[1] + 0.05, FLOOR + sill[2] + 0.17), "goes", "he goes out")
    lo, hi = (-3.66 - r, y - 0.05, FLOOR + z), (-3.66 + r, y + 0.05, FLOOR + z + 0.19)
    # He is there only between the two: so he comes where nobody sees it, and from there he goes
    a.piece("man_ladder", lo, hi, "comes", "he goes out", until="he goes up")


def ninth(a: Asset) -> None:
    """The white sheet over her desk. Once one has stood on the cross in the yard with this camera, it is drawn: the Earth, him from behind, and in pencil, at the lower edge, whoever filmed it."""
    p = a.near
    w, h = 0.2, 0.148
    with on(p, "E", -6.10, 1.80, 1.44), at(p, (-0.42, -0.0062, 0.016), roll=5):
        lower, upper = p.world((-w / 2, 0, -h / 2)), p.world((w / 2, 0, h / 2))
        sheet(p, w, h, (0.98, 0.95, 0.86, 0))
        q = Painted(p, 0.00035)
        x0, x1, z0, z1 = -0.092, 0.092, -0.066, 0.066
        q.shape([(x0, z0 + 0.03), (0, z0 + 0.042), (x1, z0 + 0.034), (x1, z1), (x0, z1 - 0.001)], "#1a2450")
        q.up()
        for k in range(5):
            q.line((x0 + 0.004 + 0.02 * (k % 2), z0 + 0.052 + 0.016 * k), (x0 + 0.10 + 0.03 * (k % 3), z0 + 0.055 + 0.016 * k), "#26357a", 0.006)
        q.shape([(x0, z0), (x1, z0 + 0.001), (x1, z0 + 0.033), *[(x, z0 + 0.039 + 0.003 * math.sin(x * 70)) for x in np.linspace(0.07, -0.07, 7)], (x0, z0 + 0.030)], "#e4c446")
        for x, z, s in ((-0.075, 0.05, 0.005), (-0.05, 0.022, 0.004), (-0.022, 0.056, 0.0045), (0.004, 0.028, 0.0035), (0.083, 0.008, 0.004), (0.02, 0.058, 0.003), (-0.082, 0.004, 0.003)):
            q.star(x, z, s, "#f0dc88", x * 90)
        q.shape([(0.055 + 0.0245 * math.cos(t), 0.036 + 0.0245 * math.sin(t)) for t in np.arange(26) / 26 * 2 * math.pi], "#2f62c8")
        q.up()
        for x, z, s, sq in ((0.047, 0.043, 0.010, 0.8), (0.062, 0.030, 0.008, 1.3), (0.050, 0.022, 0.004, 0.7)):
            q.spot(x, z, s, "#3f9a4c", round(x * 999), sq)
        for x, z, s in ((-0.066, z0 + 0.018, 0.009), (0.074, z0 + 0.013, 0.010), (-0.03, z0 + 0.008, 0.006)):
            q.spot(x, z, s, "#c09a2c", round(s * 999), 0.45)
        for s in (-1, 1):  # the ladder's end
            q.line((-0.060 + s * 0.0055, z0 + 0.024), (-0.056 + s * 0.0045, z0 + 0.062), "#c88a48", 0.0025)
        for k in range(3):
            q.line((-0.0655 + 0.0011 * k, z0 + 0.033 + 0.010 * k), (-0.0535 + 0.0011 * k, z0 + 0.0335 + 0.010 * k), "#c88a48", 0.0022)
        q.up()
        painted_man(q, -0.008, z0 + 0.026, 0.060, behind=True, up=0.98)
        lead = "#6e6a62"  # and one she has not got to yet: no colour, for she does not know who it is
        q.level = 4
        x, z = 0.036, z0 + 0.002
        for u, v in pairwise([(x - 0.007, z), (x - 0.008, z + 0.016), (x - 0.004, z + 0.020), (x + 0.004, z + 0.020), (x + 0.008, z + 0.016), (x + 0.007, z)]):
            q.line(u, v, lead, 0.0011)
        head = [(x + 0.0055 * math.cos(t), z + 0.0265 + 0.006 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 11)]
        for u, v in pairwise(head):
            q.line(u, v, lead, 0.0011)
        for u, v in (((x - 0.007, z + 0.016), (x - 0.010, z + 0.024)), ((x - 0.010, z + 0.024), (x - 0.007, z + 0.028))):
            q.line(u, v, lead, 0.0011)
        q.shape([(x - 0.013, z + 0.0245), (x - 0.0045, z + 0.0245), (x - 0.0045, z + 0.0315), (x - 0.013, z + 0.0315)], COAL)
        q.up()
        q.spot(x - 0.0065, z + 0.0298, 0.0011, "#d02a20")
        with at(p, (0.0, -0.0026, h / 2 - 0.008), pitch=90):
            disc(p, (0, 0, 0.004), 0.0048, "plastic", srgb("#2c7a4a", "plastic"), 10)
            p.lathe([(0.0048, 0.0005), (0.0048, 0.004)], "plastic", 10, tint=srgb("#2c7a4a", "plastic"))
    for box in ((-0.1, 10.1, 1.3, 11.6),):
        a.deed("filmed", box)
    x = sorted((lower[0], upper[0]))
    c = (lower + upper) / 2
    a.piece("ninth", (x[0] - 0.012, float(c[1]) - 0.112, float(c[2]) - 0.0865), (x[1] - 0.0005, float(c[1]) + 0.112, float(c[2]) + 0.0865), "comes", "filmed")


def hand(p: Mesh, x: float, z: float, turn: float, left: bool, y: float, k: float = 1.0, strength: float = 1.0) -> None:
    """A small wet hand on a wall, fingers up: palm in two parts, five fingers, the thumb out; it has run a little."""
    m = -1 if left else 1
    tint = tuple(a_ * strength + b_ * (1 - strength) for a_, b_ in zip(srgb(DYE, "paint"), srgb("#a8a0b8", "paint"), strict=True))
    with at(p, (x, y, z), roll=turn, scale=(m * k, 1, k)):
        parts = [smoothed([(-0.026, -0.030), (0.004, -0.036), (0.022, -0.024), (0.029, 0.010), (0.026, 0.024), (-0.024, 0.027), (-0.031, 0.004)], 2)]
        for bx, bz, long, lean, r in ((-0.0245, 0.036, 0.027, 9, 0.0056), (-0.0085, 0.040, 0.035, 3, 0.0062), (0.0080, 0.0395, 0.033, -3, 0.0060), (0.0235, 0.034, 0.024, -11, 0.0052), (-0.036, -0.002, 0.024, 48, 0.0068)):
            c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean))
            pill = [(r * math.cos(t), (long if math.sin(t) > 0 else 0) + r * 1.1 * math.sin(t)) for t in np.arange(14) / 14 * 2 * math.pi]
            parts.append(np.array([(bx + u * c - v * s, bz + u * s + v * c) for u, v in pill]))
        for i, q in enumerate(parts):
            p.poly([(float(u), -0.0003 - 0.00004 * i, float(v)) for u, v in q], "paint", dim(tint, 1 + 0.12 * math.sin(i * 2.2)))
        for u, long in ((0.004, 0.10), (-0.017, 0.045)):  # and down it went
            r = 0.0019
            p.poly([(u - r, -0.0005, -0.030), (u - r * 0.6, -0.0005, -0.030 - long * 0.8), (u - r * 1.2, -0.0005, -0.030 - long), (u, -0.0005, -0.034 - long), (u + r * 1.2, -0.0005, -0.030 - long), (u + r * 0.6, -0.0005, -0.030 - long * 0.8), (u + r, -0.0005, -0.030)], "paint", dim(tint, 1.1))


def dyed_tub(p: Mesh) -> None:
    """Round the tub: her hands on the tiles, where she got in after the sheet and where she held on; the packets, a wooden spoon gone blue."""
    with on(p, "S", -5.25, 0.18):
        hand(p, 0.12, 0.79, -10, False, -0.0102)
        hand(p, -0.10, 0.70, 14, True, -0.0102, 0.98)
        hand(p, 0.27, 0.62, -34, False, -0.0102, 1.0, 0.7)
    with at(p, (-4.99, 0.9400, 0.0), 180):  # one over the rim, on the apron: that is how she got out
        hand(p, 0.42, 0.24, 172, True, -0.0008, 1.0)
    for k, (x, y, yaw) in enumerate(((-5.90, 0.80, 24), (-5.86, 0.875, -38))):  # two packets, torn open
        with at(p, (x, y, 0.4215 + 0.012 * k), yaw):
            p.bevel_box((-0.038, -0.027, 0), (0.038, 0.027, 0.012), 0.002, "paper", ink("#e8e2d0"))
            level(p, -0.034, -0.024, 0.016, 0.024, 0.0123, "paper", ink(DYE))
            p.poly([(0.020 + 0.012 * math.cos(t), 0.012 * math.sin(t), 0.0124) for t in np.arange(12) / 12 * 2 * math.pi], "paper", ink("#16287a"))
    spoon = [(-5.745, 0.875, 0.4275), (-5.62, 0.885, 0.4285), (-5.44, 0.90, 0.4275)]
    p.tube(bend(spoon, 3), [0.0045, *[0.0052] * 5, 0.0058], "oak", 10, (0.62, 0.52, 0.42, 0))
    with at(p, (-5.775, 0.872, 0.4295), 5):
        loops(p, [raise_(np.array([(0.036 * s * math.cos(t), 0.0215 * s * math.sin(t)) for t in np.arange(18) / 18 * 2 * math.pi]), z) for s, z in ((0.7, -0.006), (1.0, -0.001), (0.96, 0.003), (0.7, -0.0015), (0.2, -0.003))], "oak", srgb("#2c4aa8", "oak"), cap=True)


def ground(p: Mesh, x: float, y: float, r: float) -> float:
    """How high something lies there on the floor (a runner, a doorstep), of what has been built by now."""
    if not hasattr(p, "_low"):
        v = np.vstack(p.verts) - (0, 0, FLOOR)
        lows = [f for f, m in zip(p.faces, p.mats, strict=True) if m in ("wool", "carpet", "linoleum", "tile", "oak", "metal", "wood_raw")]
        lows = [q for f in lows if (q := v[list(f)])[:, 2].max() < 0.06]
        p._low = (np.array([q.min(0) for q in lows]).reshape(-1, 3), np.array([q.max(0) for q in lows]).reshape(-1, 3))
    lo, hi = p._low
    here = (lo[:, 0] < x + r) & (hi[:, 0] > x - r) & (lo[:, 1] < y + r) & (hi[:, 1] > y - r)
    return float(hi[here, 2].max()) if here.any() else 0.0


TRAIL = ((-5.52, 1.75), (-5.50, 2.60), (-5.46, 3.30), (-5.30, 3.72), (-4.45, 3.80), (-3.75, 3.05), (-3.25, 2.18), (-1.60, 2.08), (-0.55, 2.85), (-0.17, 4.05), (-0.20, 5.05), (-0.62, 6.20), (-0.92, 7.05), (-0.95, 7.55))
"""How she carried two wet sheets from the tub to the yard: the way everybody goes in this house, all of it."""


def trail(p: Mesh) -> None:
    """Drops of blue from the bath to the back door, thick at first, and her bare feet as far as the living room."""
    rng = np.random.default_rng(409)
    q = np.array(TRAIL)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    place = lambda s: np.array([np.interp(s, run, q[:, k]) for k in (0, 1)])
    dye = {m: srgb(DYE, m) for m in ("carpet", "linoleum", "tile", "wool")}

    def drop(x: float, y: float, r: float, seed: int) -> None:
        soft = y < 4.35 and not (x < -4.45 and y < 3.3)  # carpet and runner drink it, lino and tiles do not
        mat = "carpet" if soft else "linoleum"
        z = max(ground(p, x, y, r), 0.0)
        if soft:
            under = CARPET["living"] if x > -4.45 else srgb("#6a2226", "carpet")
            rim = tuple(0.55 * a_ + 0.45 * b_ for a_, b_ in zip(dye["carpet"], under, strict=True))
            p.poly([(u, v, z + 0.0012) for u, v in blob(x, y, r * 1.35, seed, 12, 0.92)], mat, rim)
        p.poly([(u, v, z + 0.0019) for u, v in blob(x, y, r, seed, 12, 0.92)], mat if soft else "glaze", dye["carpet"] if soft else srgb(DYE, "glaze"))
    s, k = 0.05, 0
    while s < run[-1] - 0.12:
        c, d = place(s), place(s + 0.05) - place(s - 0.05)
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        gone = s / run[-1]
        off = (0.05 + 0.03 * math.sin(k * 1.9)) * (1 if k % 2 else -1) + float(rng.normal(0, 0.03))
        x, y = c + np.array([-d[1], d[0]]) * off
        r = float(rng.uniform(0.011, 0.027)) * (1.15 - 0.4 * gone) * (1.6 if k % 7 == 4 else 1)
        drop(float(x), float(y), r, k)
        if k % 3 == 0:  # and what splashed off it
            for _ in range(2):
                t = float(rng.uniform(0, 6.28))
                drop(float(x) + math.cos(t) * r * 2.4, float(y) + math.sin(t) * r * 2.1, r * 0.28, k + 50)
        s += float(rng.uniform(0.05, 0.12)) * (1 + 0.9 * gone)
        k += 1
    # Bare feet, nineteen centimetres, one before the other
    s, k = 0.10, 0
    while s < 4.7:
        c, d = place(s), place(s + 0.06) - place(s - 0.06)
        d = d / float(np.linalg.norm(d))
        m, yaw = (1 if k % 2 else -1), math.degrees(math.atan2(-d[0], d[1]))
        x, y = c + np.array([d[1], -d[0]]) * 0.055 * m
        fade = max(0.0, 1 - s / 5.2) ** 0.5
        soft = not (x < -4.45 and y < 3.3)
        under = (CARPET["living"] if x > -4.45 else srgb("#6a2226", "carpet")) if soft else (0.62, 0.6, 0.54, 0)
        mat = "carpet" if soft else "tile"
        tint = tuple(a_ * fade * 0.95 + b_ * (1 - fade * 0.95) for a_, b_ in zip(dye[mat], under, strict=True))
        z = ground(p, float(x), float(y), 0.09) + 0.0010
        with at(p, (float(x), float(y), z), yaw + 7 * m * -1, scale=(m, 1, 1)):  # a left and a right one, toes along +y
            for part in (smoothed([(-0.018, -0.088), (0.014, -0.092), (0.022, -0.070), (0.015, -0.045), (0.022, -0.010), (0.034, 0.030), (0.030, 0.052), (-0.026, 0.060), (-0.032, 0.036), (-0.016, 0.000), (-0.014, -0.040), (-0.023, -0.066)], 2),):
                p.poly([(u, v, 0) for u, v in part], mat, tint)
            for t, r in enumerate((0.0125, 0.0085, 0.008, 0.0074, 0.0066)):
                p.poly([(-0.019 + 0.0135 * t + r * math.cos(e), 0.074 - 0.0021 * t * t + r * 1.1 * math.sin(e), 0) for e in np.arange(12) / 12 * 2 * math.pi], mat, tint)
        s += 0.36
        k += 1


def paints(p: Mesh) -> None:
    """Where an Earth was painted: yesterday's paper, a round clean place in a ring of blue and green, three jars, the brush across one of them, a saucer."""
    from forms import newspaper  # drawn there for the shoes she whitens

    with at(p, (0, 0, 0.0006), 90):
        newspaper(p, 0.42, 0.58, heavy=((0.0, 0.0, 0.17),), curls=(0.006, 0.018, 0.010, 0.022), seed=4.5, leaves=1)
    rng = np.random.default_rng(31)
    n = 40
    t = np.arange(n) / n * 2 * math.pi
    r0, r1 = 0.121 + 0.0015 * np.sin(t * 3), 0.148 + 0.010 * np.sin(t * 4 + 1) + 0.008 * np.sin(t * 9) + 0.005 * np.sin(t * 17 + 2)
    v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n, 0.0052)] for r in (r0, r1)])
    patch(p, v, [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], "paper", [ink("#3f9a4c") if 5 <= i <= 9 or 22 <= i <= 27 else dim(ink("#2f62c8"), 0.9 + 0.2 * (i % 2)) for i in range(n)], smooth=False)
    for k in range(46):  # strokes that ran on past its edge
        t = k / 46 * 2 * math.pi + float(rng.uniform(-0.05, 0.05))
        r0, long, wide = 0.135, float(rng.uniform(0.012, 0.052)), float(rng.uniform(0.008, 0.015))
        hue = ("#2f62c8", "#2f62c8", "#2450a8", "#3f9a4c", "#2f62c8", "#e8e8e4")[int(rng.integers(6))]
        c, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        v = [c * r0 - n * wide / 2, c * (r0 + long) - n * wide * 0.2, c * (r0 + long * 1.05) + n * wide * 0.25, c * r0 + n * wide / 2]
        p.poly([(float(x), float(y), 0.0056 + 0.00004 * k) for x, y in v], "paper", ink(hue))
    for x, y, hue, full in ((-0.235, 0.135, "#2f62c8", 0.6), (-0.262, 0.045, "#3f9a4c", 0.75), (-0.185, 0.185, "#e8e6de", 0.9)):  # jars of poster paint
        with at(p, (x, y, 0.004)):
            z = 0.012 + 0.052 * full
            p.lathe([(0.026, 0), (0.0285, 0.003), (0.0285, z)], "glaze", 20, tint=srgb(hue, "glaze"))
            p.lathe([(0.0285, z), (0.0285, 0.060), (0.0255, 0.066), (0.0255, 0.076), (0.0225, 0.076), (0.0225, 0.066), (0.0262, 0.058), (0.0262, z - 0.001)], "glaze", 20, tint=srgb("#b8c0bc", "glaze"))
            disc(p, (0, 0, z - 0.001), 0.0262, "glaze", srgb(hue, "glaze"), 20)
            p.poly([(0.0288 * math.cos(t), 0.0288 * math.sin(t), h_) for t, h_ in ((-2.0, 0.018), (-1.1, 0.018), (-1.1, 0.045), (-2.0, 0.045))], "paper", ink("#e8e0c8"))
    with at(p, (-0.235, 0.135, 0.0835), -28):  # her brush, laid over the blue one
        p.tube([(-0.115, 0, 0.004), (-0.02, 0, 0.0015), (0.06, 0, -0.001)], [0.0022, 0.0042, 0.0034], "paint", 10, srgb("#c8a020"), caps=True)
        p.tube([(0.058, 0, -0.001), (0.082, 0, -0.002)], [0.0036, 0.0048], "chrome", 10, (0.45, 0.45, 0.45, 0), caps=False)
        p.tube([(0.082, 0, -0.002), (0.094, 0, -0.0028), (0.108, 0, -0.0045), (0.114, 0, -0.006)], [0.0050, 0.0062, 0.0040, 0.0006], "wool", 10, srgb("#2f62c8", "wool"))
    with at(p, (0.225, -0.16, 0.004)):  # a saucer with the three run together
        p.lathe([(0.030, 0), (0.034, 0.002), (0.053, 0.0125), (0.054, 0.0148), (0.051, 0.0148), (0.031, 0.0052), (0.0004, 0.0048)], "glaze", 26, tint=srgb("#d8d4c8", "glaze"))
        for k, (x, y, r, hue) in enumerate(((-0.010, 0.006, 0.017, "#2f62c8"), (0.013, -0.006, 0.014, "#3f9a4c"), (0.003, 0.015, 0.009, "#8ab8d8"))):
            p.poly([(u, v, 0.0056 + 0.0003 * k) for u, v in blob(x, y, r, k + 3, 18)], "glaze", srgb(hue, "glaze"))


def bare_bulb(p: Mesh) -> None:
    """Over the rug in the baby's room, where there was a paper lantern until this afternoon: flex, socket, a bulb that is off, and the hoop of wire that held it open."""
    ivory, wire = srgb("#cfc4a4", "plastic"), (0.42, 0.42, 0.42, 0)
    p.lathe([(0.052, 0), (0.052, -0.008), (0.044, -0.020), (0.012, -0.030), (0.0045, -0.034)][::-1], "plastic", 24, tint=ivory)
    p.tube([(0, 0, -0.03), (0.002, 0.001, -0.2), (0, 0, -0.385)], 0.0032, "plastic", 7, ivory, caps=False)
    p.lathe([(0.0005, -0.452), (0.0165, -0.452), (0.0185, -0.446), (0.0185, -0.412), (0.012, -0.392), (0.005, -0.382)], "plastic", 18, tint=ivory)
    p.lathe([(0.0004, -0.548), (0.0135, -0.545), (0.0245, -0.535), (0.0298, -0.520), (0.0298, -0.507), (0.0245, -0.490), (0.0160, -0.472), (0.0135, -0.452)], "enamel", 20, tint=(0.82, 0.80, 0.74, 0))
    for s in (-1, 1):  # the hoop: hooked into the socket's ring above, sprung open below, askew now that nothing holds it
        with at(p, (0, 0, -0.44), 24, roll=5):
            p.tube(bend([(s * 0.018, 0, 0.0), (s * 0.075, 0, 0.022), (s * 0.115, 0, -0.03), (s * 0.120, 0, -0.10), (s * 0.085, 0, -0.165), (s * 0.02, 0, -0.178), (0, 0, -0.176)], 3), 0.0014, "chrome", 6, wire, caps=False)
    with at(p, (0, 0, -0.44), 24, roll=5):
        t = np.linspace(0, 2 * math.pi, 13)  # never by quarters: a bar that turns ninety degrees in one step loses its way (kit.tube), and once threw a wire through the whole house
        p.tube(np.c_[-0.0195 * np.cos(t), 0.0195 * np.sin(t), 0 * t], 0.0016, "chrome", 6, wire, caps=False)


def hat_box(p: Mesh) -> None:
    """For what he was married in: striped card, its lid leaned on it, tissue inside with the shape of a crown pressed into it, and nothing there."""
    n, r, h = 44, 0.178, 0.165
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda k, z: np.c_[k * np.cos(t), k * 0.9 * np.sin(t), np.full(n, z)]
    cream, plum = ink("#d8cba8"), ink("#5a2a3a")
    wall = [ring(r, 0.0), ring(r, h)]
    patch(p, np.vstack(wall), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "paper", [plum if i % 4 == 0 else cream for i in range(n)])
    loops(p, [ring(r, h), ring(r - 0.0025, h), ring(r - 0.003, 0.05)], "paper", [dim(cream, 1.0), dim(cream, 1.0), dim(cream, 0.55)])
    rng = np.random.default_rng(8)
    rows = []
    for k, z in ((0.985, 0.120), (0.86, 0.148), (0.74, 0.132), (0.60, 0.120), (0.535, 0.075), (0.52, 0.040), (0.25, 0.037)):  # tissue: a rim for the brim, a well for the crown
        crease = 0.010 * np.sin(t * 9 + k * 20) + 0.007 * np.sin(t * 17 + k * 33) + rng.uniform(-0.004, 0.004, n)
        rows.append(ring(r * k, z) + np.c_[np.zeros((n, 2)), crease * (0.25 if k < 0.55 else 1.0)])
    loops(p, rows, "paper", [(0.9, 0.88, 0.82, 0), (0.95, 0.93, 0.88, 0), (0.95, 0.93, 0.88, 0), (0.9, 0.88, 0.82, 0), (0.7, 0.68, 0.62, 0), (0.52, 0.50, 0.45, 0), (0.55, 0.53, 0.48, 0)], cap=True)
    # The lid leans against it, upside to the room
    with at(p, (0.0, -0.1665, 0.170), pitch=-107):
        q = r + 0.005
        lid = [ring(q, -0.036), ring(q, 0.0), ring(q - 0.004, 0.0035)]
        patch(p, np.vstack(lid[:2]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "paper", [plum if i % 4 == 0 else cream for i in range(n)])
        loops(p, [lid[1], lid[2]], "paper", cream, cap=True)
        inner = [ring(q - 0.002, -0.036), ring(q - 0.0025, -0.001)]
        p.add(np.vstack(inner), [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], "paper", dim(cream, 0.7), smooth=True)
        p.poly([tuple(v) for v in inner[1][::-1]], "paper", dim(cream, 0.75))


def cut_foil(p: Mesh, holes: int = 9) -> None:
    """A length of kitchen foil, flat on its shining side, with stars cut out of it by the cutter for the biscuits: what lies beneath shows through them. Its last hand's breadth is still on the roll."""
    rng = np.random.default_rng(5)
    w, _d = 0.27, 0.36
    grey = [(g, g, g * 1.03, 0) for g in (0.62, 0.70, 0.56, 0.66)]
    centres = [(-0.085 + 0.085 * (k % 3) + 0.008 * math.sin(k * 3), -0.115 + 0.092 * (k // 3) + 0.006 * math.cos(k * 5)) for k in range(holes)]
    # Each star's cell: a ring from its outline to the cell's border; between them nothing overlaps
    xs, ys = np.linspace(-w / 2, w / 2, 4), np.array([-0.163, -0.071, 0.021, 0.113])
    lift = lambda x, y: 0.0016 + 0.0022 * abs(math.sin(x * 31 + y * 17)) + 0.012 * max(0.0, (abs(x) / (w / 2)) ** 8) * (0.5 + 0.5 * math.sin(y * 20))
    for k, (cx, cy) in enumerate(centres):
        i, j = k % 3, k // 3
        inner = star_points(0.034, 5, 0.46, math.pi / 2 + float(rng.uniform(-0.4, 0.4)))
        outer = []
        for x, y in inner:  # the same ray, as far as the border of its cell
            f = min(((xs[i + 1] if x > 0 else xs[i]) - cx) / x if abs(x) > 1e-6 else 9, ((ys[j + 1] if y > 0 else ys[j]) - cy) / y if abs(y) > 1e-6 else 9)
            outer.append((cx + x * f, cy + y * f))
        ring, corners = [], [(xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1]), (xs[i], ys[j]), (xs[i + 1], ys[j])]
        for a_, b_ in zip(outer, outer[1:] + outer[:1], strict=True):
            ring.append([a_, *[c for c in corners if abs(a_[0] - b_[0]) > 1e-6 and abs(a_[1] - b_[1]) > 1e-6 and ((abs(c[0] - a_[0]) < 1e-6 and abs(c[1] - b_[1]) < 1e-6) or (abs(c[1] - a_[1]) < 1e-6 and abs(c[0] - b_[0]) < 1e-6))], b_])
        m = len(inner)
        for e in range(m):
            u, v = inner[e], inner[(e + 1) % m]
            face = [(cx + v[0], cy + v[1]), (cx + u[0], cy + u[1]), *ring[e]]
            c = grey[int(rng.integers(4))]
            p.poly([(x, y, lift(x, y)) for x, y in face], "chrome", c)
    y0 = ys[-1]
    q = [(x, y0, lift(x, y0)) for x in np.linspace(-w / 2, w / 2, 7)]
    far = [(x, y0 + 0.075, 0.030 + 0.001 * math.sin(k * 3)) for k, x in enumerate(np.linspace(-w / 2, w / 2, 7))]
    for k in range(6):
        p.poly([q[k], q[k + 1], far[k + 1], far[k]], "chrome", grey[k % 4])
    with at(p, (0, y0 + 0.085, 0.024), roll=90):  # the roll, in no box any more
        p.lathe([(0.0145, -w / 2 - 0.004), (0.0235, -w / 2), (0.0238, w / 2), (0.0145, w / 2 + 0.004)], "chrome", 22, tint=grey[1])
        for s in (-1, 1):
            p.lathe([(0.0145, s * (w / 2 + 0.004)), (0.0125, s * (w / 2 + 0.004)), (0.0125, s * (w / 2 - 0.03))][:: s], "paper", 18, tint=ink("#a89470"))


def ticket(p: Mesh, number: str) -> None:
    """Hers, for tonight: yellow card, a star out of blue paper, a number, a row of holes where it is torn. Upright, facing -y, middle at the origin."""
    w, h, card = 0.092, 0.042, ink("#e8c23c")
    p.poly([(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2 + 0.0006), (w / 2 - 0.0008, 0, h / 2), (-w / 2 + 0.0005, 0, h / 2 - 0.0005)], "paper", card)
    p.poly([(-w / 2, 0.0006, -h / 2), (-w / 2, 0.0006, h / 2), (w / 2, 0.0006, h / 2), (w / 2, 0.0006, -h / 2)], "paper", dim(card, 0.8))
    for z in (-h / 2 + 0.003, h / 2 - 0.004):
        quad(p, -w / 2 + 0.004, z, w / 2 - 0.004, z + 0.0011, "paper", ink("#c83a2c"), -0.0003)
    with at(p, (-0.018, -0.0004, 0.0), roll=7):
        star(p, 0.0135, "paper", ink(NIGHT))
    for k in range(9):
        quad(p, 0.0135, -h / 2 + 0.0022 + 0.0044 * k, 0.0147, -h / 2 + 0.0042 + 0.0044 * k, "paper", ink("#7a5a20"), -0.0003)
    write(p, number, 0.0225, -0.0115, 0.022, ink("#c83a2c"), -0.0004, 0.16)


def fallen_star(p: Mesh, r: float, turn: float) -> None:
    """One that did not get as far as the sky: foil, a little bent, on the floor."""
    with flatly(p, 0, 0, 0.004), at(p, roll=turn):
        star(p, r, "chrome", (0.66, 0.66, 0.68, 0), 0.004)


def way_out(p: Mesh) -> None:
    """At the back door, which nobody has shut: what the wind brought over the sill, three pegs that fell."""
    for x, y, rx, ry, tall, seed, n in ((-0.98, 7.40, 0.30, 0.17, 0.045, 4, 36), (-0.72, 7.30, 0.17, 0.12, 0.025, 9, 30), (-1.18, 7.22, 0.10, 0.09, 0.017, 6, 24)):
        drift(p, x, y, rx, ry, tall, seed, n)
    for x, y, yaw in ((-1.07, 6.86, 24), (-0.99, 6.80, 78)):
        with at(p, (x, y, 0.0075), yaw):
            for s in (-1, 1):  # two slips of beech and a spring
                p.bevel_box((-0.036, s * 0.0045 - 0.0035, -0.0055), (0.036, s * 0.0045 + 0.0035, 0.0055), 0.0015, "wood_raw", (0.74, 0.6, 0.42, 0))
            p.tube([(0.004, 0.0105 * math.cos(t), 0.0075 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)], 0.0012, "chrome", 5, caps=False)


def film(a: Asset) -> None:
    p = a.near
    with on(p, "N", 0.66, 4.30, 1.635, roll=-0.9):  # over the switch
        poster(p)
    with at(p, (-2.60, 1.99, 0), 197):  # facing the window
        cross(p)
    with at(p, (-2.21, 1.80, 0.0052), 168):  # let go of beside it
        clapper(p)
    climber(a)
    ninth(a)
    dyed_tub(p)
    trail(p)
    with at(p, (-7.44, 6.02, CEIL)):
        bare_bulb(p)
    # Four on the low table, for the four of them; and one more in the frame of the glass by the front door
    with at(p, (-2.4, 2.78, 0), -4):
        for k in range(4):
            with flatly(p, 0.216 - 0.112 * k, 0.198 + 0.006 * math.sin(k * 2.3), 0.4116, 180 + 5 * math.sin(k * 2.9)):
                ticket(p, str(k + 1))
    with on(p, "E", 0.95, 2.02, 1.255), at(p, (-0.112, -0.030, 0), roll=12):
        ticket(p, "5")
    # On the kitchen's floor, half way to the yard: here the Earth was painted and the stars were cut
    with at(p, (0.42, 6.02, 0), 17):
        paints(p)
    with at(p, (0.02, 5.46, 0.0004), -31):
        cut_foil(p)
        with at(p, (0.19, -0.05, 0.0004), 40):
            cutter(p, "star", 0.034)
    for x, y, r, turn in ((-0.42, 6.35, 0.034, 20), (-0.86, 6.98, 0.03, 50), (0.10, 5.76, 0.034, 5)):
        with at(p, (x, y, 0)):
            fallen_star(p, r, turn)
    with at(p, (-3.0, 5.60, 0), -52):
        hat_box(p)
    way_out(p)
