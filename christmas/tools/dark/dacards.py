"""What he painted for her: small white cards, one thing on each, in sign writer's enamel. Flat colours, a black line of one width round them, one light on each round thing. A card stands on y 0, faces -y, its middle at the origin.
`cup` comes in ten states: as he began, with the word in gold and black, and as it had to become. The last card of all, `himself`, is not finished."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from kit import Mesh, Tint, srgb
from small import write
from things import at, dim, quad

BLACK, RED, GOLD, BLUE, GREEN, OCHRE = (srgb(c, "paint") for c in ("#1b1a1c", "#a82c22", "#b8892e", "#2f5f93", "#3f6e44", "#b98a48"))
PINK, GREY, PENCIL = srgb("#c89a80", "paint"), srgb("#8a8d90", "paint"), srgb("#6f6b66", "paper")
CARD: Tint = srgb("#d8d3c4", "paper")
LAID = 0.00035
"""Each coat of paint over the last, metres."""
Points = Sequence[tuple[float, float]]
LUMINOUS: Tint = srgb("#c3ccb0", "paint")
"""Zinc sulphide in clear varnish: by lamplight a pale green one hardly sees on a wall. When the lamp goes out it gives back for a while what it took."""
GLOWS: list[tuple[np.ndarray, Callable[[Brush], None], float, float]] = []
"""What does so: where it is (its frame), what is painted there, how large, how bright. build_dark.py makes an asset of its own of it, `dark_glow`, for the page to show while the bulb is off."""


class Brush:
    """Paints on a card: everything later lies over everything earlier."""

    def __init__(self, p: Mesh, k: float = 1.0) -> None:
        self.p, self.k, self.y = p, k, -0.0011

    def fill(self, points: Points, tint: Tint) -> None:
        self.y -= LAID
        q = np.array(points) * self.k
        turn = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        self.p.poly([(x, self.y, z) for x, z in (q if turn > 0 else q[::-1])], "paint", tint)

    def line(self, points: Points, w: float = 0.0048, tint: Tint = BLACK, shut: bool = False, taper: bool = False, mat: str = "paint") -> None:
        """One stroke of a brush, as wide as it is told, round at its ends; taper: it runs out."""
        self.y -= LAID
        q = np.array(points, float) * self.k
        if shut:
            q = np.vstack([q, q[:1]])
        d = np.gradient(q, axis=0)
        if shut:
            d[0] = d[-1] = q[1] - q[-2]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n = np.c_[-d[:, 1], d[:, 0]] * w * self.k / 2
        if taper:
            n *= np.interp(np.linspace(0, 1, len(q)), [0, 0.15, 0.75, 1], [0.7, 1, 0.9, 0.25])[:, None]
        v = np.vstack([q + n, q - n])
        m = len(q)
        self.p.add(np.c_[v[:, 0], np.full(2 * m, self.y), v[:, 1]], [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], mat, tint)
        if not shut:
            for c, s in ((q[0], -d[0]), (q[-1], d[-1])):
                a = math.atan2(s[1], s[0])
                r = float(np.linalg.norm(n[0 if c is q[0] else -1])) if taper else w * self.k / 2
                self.p.poly([(c[0] + r * math.cos(a + t), self.y, c[1] + r * math.sin(a + t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 6)], mat, tint)


class Glow(Brush):
    """The same hand again, but only what he went over with the luminous paint: the black lines of a card, and flowers."""

    def __init__(self, p: Mesh, k: float, much: float) -> None:
        super().__init__(p, k)
        self.y, self.tone = -0.0052, (0.34, 1.0, 0.46, 0.0065 * much)

    def fill(self, points: Points, tint: Tint) -> None:
        if tint is LUMINOUS:
            first = len(self.p.faces)
            super().fill(points, self.tone)
            self.p.mats[first:] = ["lit"] * (len(self.p.faces) - first)

    def line(self, points: Points, w: float = 0.0048, tint: Tint = BLACK, shut: bool = False, taper: bool = False, mat: str = "paint") -> None:
        if tint is BLACK:
            super().line(points, w, self.tone, shut, taper, "lit")


def bloom(b: Brush) -> None:
    """Five petals round a gap: the flower on her cup, cut out of card and dabbed on the wall."""
    for i in range(5):
        q = math.radians(90 + 72 * i)
        b.fill(oval(0.0135 * math.cos(q), 0.0135 * math.sin(q), 0.0098, 0.0098, 12), LUMINOUS)


def stencilled(p: Mesh, turn: float, k: float, much: float) -> None:
    """One flower on a wall, in the frame that is current (y 0 the wall)."""
    with at(p, (0, 0.0009, 0), roll=turn):
        bloom(Brush(p, k))
        GLOWS.append((p.frames[-1].copy(), bloom, k, much))


def arc(cx: float, cz: float, rx: float, rz: float, a: float, b: float, n: int = 12) -> list[tuple[float, float]]:
    return [(cx + rx * math.cos(q), cz + rz * math.sin(q)) for q in np.radians(np.linspace(a, b, n))]


GLYPHS: dict[str, tuple[float, tuple[Points, ...]]] = {
    # A sign writer's one-stroke letters: how wide, and the strokes of a flat brush, in a box one high
    "C": (0.72, (arc(0.38, 0.5, 0.32, 0.44, 48, 318, 22),)), "U": (0.74, ([(0.1, 0.96), (0.1, 0.36), *arc(0.37, 0.34, 0.27, 0.28, 190, 350, 12), (0.64, 0.36), (0.64, 0.96)],)),
    "P": (0.68, ([(0.12, 0.04), (0.12, 0.96)], [(0.12, 0.93), (0.34, 0.93), *arc(0.36, 0.69, 0.25, 0.24, 80, -80, 12), (0.34, 0.45), (0.12, 0.45)])),
    "S": (0.66, ([*arc(0.34, 0.71, 0.25, 0.23, 40, 230, 14), *arc(0.33, 0.27, 0.27, 0.23, 62, -145, 14)],)),
    "F": (0.62, ([(0.12, 0.04), (0.12, 0.93), (0.58, 0.93)], [(0.12, 0.5), (0.47, 0.5)])), "L": (0.6, ([(0.12, 0.96), (0.12, 0.07), (0.56, 0.07)],)),
    "O": (0.82, (arc(0.41, 0.5, 0.34, 0.44, 90, 450, 28),)), "W": (1.04, ([(0.05, 0.96), (0.28, 0.04), (0.52, 0.74), (0.76, 0.04), (0.99, 0.96)],)),
    "E": (0.63, ([(0.58, 0.93), (0.12, 0.93), (0.12, 0.07), (0.6, 0.07)], [(0.12, 0.5), (0.48, 0.5)])),
    "R": (0.72, ([(0.12, 0.04), (0.12, 0.96)], [(0.12, 0.93), (0.34, 0.93), *arc(0.36, 0.7, 0.25, 0.23, 80, -80, 12), (0.34, 0.47), (0.12, 0.47)], [(0.34, 0.46), (0.64, 0.04)])),
}


def lettered(b: Brush, text: str, x: float, z: float, tall: float, tint: Tint, pen: float = 0.17, some: Sequence[int] | None = None, mat: str = "paint") -> float:
    """Text from its middle x on the line z. some: only these letters. Gives how wide it is."""
    wide = sum(GLYPHS[c][0] + 0.1 for c in text) * tall
    u = x - wide / 2 + 0.05 * tall
    for i, c in enumerate(text):
        if some is None or i in some:
            for way in GLYPHS[c][1]:
                b.line([(u + a * tall, z + q * tall) for a, q in way], pen * tall, tint, mat=mat)
        u += (GLYPHS[c][0] + 0.1) * tall
    return wide


def oval(cx: float, cz: float, rx: float, rz: float, n: int = 24, a: float = 0, b: float = 360) -> list[tuple[float, float]]:
    t = np.radians(np.linspace(a, b, n + (b - a < 360), endpoint=b - a < 360))
    return [(cx + rx * math.cos(q), cz + rz * math.sin(q)) for q in t]


def card(p: Mesh, w: float, h: float, draw: Callable[[Brush], None] | None, lean: float = 0.0, k: float = 1.0, held: str = "tape", tint: Tint = CARD, glows: float = 0.0) -> None:
    """Stiff board, its corners cut round; held by two strips of cloth tape, or by a tack. glows: its black lines are gone over with luminous paint, so bright when the lamp goes out. draw paints within about 0.11 by 0.13."""
    with at(p, roll=lean):
        r, t = 0.006, 0.0009
        q = [(x + r * math.cos(a), z + r * math.sin(a)) for x, z, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)) for a in np.radians([a0, a0 + 45, a0 + 90])]
        n = len(q)
        p.add(np.array([(x, y, z) for y in (-t, 0) for x, z in q]), [range(n), *((i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n))], "paper", tint)
        if draw:
            draw(Brush(p, k))
            if glows:
                GLOWS.append((p.frames[-1].copy(), draw, k, glows))
        pale = srgb("#b7ad92", "cloth_plain")
        if held == "tape":
            for x, turn in ((-w / 2 + 0.004, 38), (w / 2 - 0.004, -38)):
                with at(p, (x, -t - 0.0004, h / 2 - 0.004), roll=-turn):
                    quad(p, -0.017, -0.0065, 0.017, 0.0065, "cloth_plain", pale)
        elif held == "tack":
            with at(p, (0, -t, h / 2 - 0.011), pitch=90):
                p.lathe([(0.0046, 0), (0.0042, 0.0014), (0.002, 0.0022), (0.0005, 0.0024)], "metal", 12, tint=srgb("#a08a50", "metal"))


# --- What is on them
def cup(b: Brush, state: int = 9) -> None:
    """0: the word, shaded in gold, a rule above and below. 1, 2: the word and a cup with flowers and steam. 3 to 5: a cup, its word ever smaller. 6 to 8: a cup, plainer and larger. 9: five strokes."""
    word = {0: (0.036, 0.0), 1: (0.021, -0.057), 2: (0.021, -0.057), 3: (0.017, -0.057), 4: (0.014, -0.057), 5: (0.010, -0.056)}.get(state)
    if word:
        tall, z = word
        for shift, tint, pen in (((0.0016, -0.0016), GOLD, 0.2), ((0, 0), BLACK, 0.17)) if state < 3 else (((0, 0), BLACK, 0.14),):
            lettered(b, "CUPS", shift[0], z + shift[1] - (tall / 2 if state == 0 else 0), tall, tint, pen)
    if state == 0:
        for z in (-0.034, 0.034):
            b.line([(-0.05, z), (0.05, z)], 0.0026, GOLD)
            b.line([(-0.05, z + math.copysign(0.004, z)), (0.05, z + math.copysign(0.004, z))], 0.001, BLACK)
        return
    up, big = (0.012, 0.9) if state < 6 else (0.0, 1.12)
    s = lambda pts: [(x * big, z * big + up) for x, z in pts]
    wall = s([(-0.034, 0.022), (-0.0335, 0.008), (-0.031, -0.006), (-0.0265, -0.017), (-0.019, -0.026), (0.019, -0.026), (0.0265, -0.017), (0.031, -0.006), (0.0335, 0.008), (0.034, 0.022)])
    if state == 9:
        b.line(wall, 0.0066, shut=False)
        b.line(s([(-0.034, 0.022), (0.034, 0.022)]), 0.0066)
        b.line(s([(0.033, 0.014), (0.048, 0.012), (0.049, -0.004), (0.031, -0.008)]), 0.0066)
        return
    ear = s(oval(0.036, 0.004, 0.0145, 0.013, 12, -95, 95))
    b.line(ear, 0.0082 if state < 6 else 0.0095)
    b.line(ear, 0.0036, (*srgb("#d9d6cc", "paint")[:3], 0) if state < 8 else RED)
    b.fill(wall, srgb("#d9d6cc", "paint") if state < 8 else RED)
    if state < 6:
        b.fill(s(oval(0, -0.0285, 0.046, 0.0055)), srgb("#d9d6cc", "paint"))
        b.line(s(oval(0, -0.0285, 0.046, 0.0055)), 0.0026, shut=True)
    if state <= 4:  # a sprig on it, five petals and two leaves; later three; later a band
        for a in range(5 if state < 4 else 3):
            q = math.radians(90 + a * (72 if state < 4 else 120))
            b.fill(s(oval(0.0055 * math.cos(q) - 0.002, 0.002 + 0.0055 * math.sin(q), 0.0042, 0.0042, 10)), BLUE)
        b.fill(s(oval(-0.002, 0.002, 0.0026, 0.0026, 8)), GOLD)
        for g in (-1, 1):
            b.line(s([(-0.002, -0.004), (g * 0.012 - 0.002, -0.013)]), 0.0032, GREEN, taper=True)
    elif state < 8:
        b.fill(s([(-0.0335, 0.012), (-0.0325, 0.0), (0.0325, 0.0), (0.0335, 0.012)]), BLUE)
    b.line(wall, 0.0042 if state < 6 else 0.0055)
    rim = s(oval(0, 0.022, 0.034, 0.0068))
    b.fill(rim, srgb("#7a4a26", "paint") if state < 8 else dim(RED, 0.6))
    b.line(rim, 0.0036 if state < 6 else 0.005, shut=True)
    if state < 4:  # steam
        for x in (-0.012, 0.006):
            b.line(s([(x + 0.004 * math.sin(t * 3.4), 0.034 + 0.026 * t) for t in np.linspace(0, 1, 9)]), 0.0022, GREY, taper=True)
    if state in (6, 7):
        b.line(s([(-0.024, 0.008), (-0.021, -0.012)]), 0.003, srgb("#efece2", "paint"), taper=True)


def plate(b: Brush) -> None:
    for r, c in ((0.047, srgb("#d9d6cc", "paint")), (0.031, srgb("#cbc8be", "paint"))):
        b.fill(oval(0, 0, r, r, 32), c)
        b.line(oval(0, 0, r, r, 32), 0.0048, shut=True)
    b.line(oval(0, 0, 0.039, 0.039, 32), 0.0024, BLUE, shut=True)


def glass(b: Brush) -> None:
    b.fill([(-0.0235, 0.01), (-0.02, -0.045), (0.02, -0.045), (0.0235, 0.01)], srgb("#7fa3bc", "paint"))
    b.line([(-0.028, 0.046), (-0.021, -0.047), (0.021, -0.047), (0.028, 0.046)], 0.005)
    b.line(oval(0, 0.046, 0.028, 0.006), 0.0042, shut=True)
    b.line(oval(0, 0.01, 0.0235, 0.0045), 0.0026, shut=True)
    b.line([(-0.015, -0.002), (-0.0135, -0.034)], 0.0034, srgb("#dfe6e6", "paint"), taper=True)


def bowl(b: Brush) -> None:
    b.fill(oval(0, 0.012, 0.046, 0.05, 20, 180, 360), OCHRE)
    b.line(oval(0, 0.012, 0.046, 0.05, 20, 180, 360), 0.005)
    b.fill(oval(0, 0.012, 0.046, 0.0095), dim(OCHRE, 0.55))
    b.line(oval(0, 0.012, 0.046, 0.0095), 0.0045, shut=True)
    b.line([(-0.018, -0.04), (0.018, -0.04)], 0.006)


def pan(b: Brush) -> None:
    b.fill([(-0.05, 0.016), (-0.047, -0.026), (0.013, -0.026), (0.016, 0.016)], GREY)
    b.line([(-0.05, 0.016), (-0.047, -0.026), (0.013, -0.026), (0.016, 0.016)], 0.005, shut=True)
    b.line([(0.016, 0.01), (0.055, 0.013)], 0.009)
    b.line([(-0.04, 0.006), (-0.038, -0.016)], 0.0034, srgb("#cfd0cd", "paint"), taper=True)


def spoon(b: Brush) -> None:
    for x, kind in ((-0.022, "fork"), (0.0, "knife"), (0.022, "spoon")):
        b.line([(x, -0.05), (x, 0.01)], 0.0062)
        if kind == "spoon":
            b.fill(oval(x, 0.028, 0.0105, 0.02), BLACK)
            b.fill(oval(x, 0.028, 0.006, 0.0145), GREY)
        elif kind == "fork":
            b.line([(x - 0.008, 0.046), (x - 0.008, 0.018), (x, 0.01), (x + 0.008, 0.018), (x + 0.008, 0.046)], 0.004)
            b.line([(x, 0.012), (x, 0.046)], 0.004)
        else:
            b.fill([(x - 0.0035, 0.004), (x + 0.0075, 0.012), (x + 0.0065, 0.042), (x - 0.0035, 0.05)], BLACK)


def milk(b: Brush) -> None:
    v = [(-0.018, -0.048), (0.018, -0.048), (0.018, 0.008), (0.0095, 0.026), (0.0095, 0.046), (-0.0095, 0.046), (-0.0095, 0.026), (-0.018, 0.008)]
    b.fill(v, srgb("#dcdad0", "paint"))
    b.line(v, 0.005, shut=True)
    b.fill([(-0.011, 0.04), (0.011, 0.04), (0.011, 0.051), (-0.011, 0.051)], BLUE)


def flame(b: Brush) -> None:
    """Not this. A flame, a red stroke through it."""
    b.fill([(0, 0.046), (0.011, 0.022), (0.025, 0.004), (0.026, -0.02), (0.014, -0.04), (-0.014, -0.04), (-0.026, -0.02), (-0.022, 0.002), (-0.010, 0.014)], srgb("#c8641e", "paint"))
    b.fill([(0.002, 0.012), (0.011, -0.006), (0.012, -0.024), (0.0, -0.036), (-0.012, -0.024), (-0.009, -0.006)], srgb("#d8a83a", "paint"))
    b.line(oval(0, 0, 0.056, 0.056, 32), 0.0068, RED, shut=True)
    b.line([(-0.038, 0.038), (0.038, -0.038)], 0.0068, RED)


def closet(b: Brush) -> None:
    white = srgb("#dcdad0", "paint")
    for v in ([(0.012, 0.002), (0.036, 0.002), (0.036, 0.045), (0.012, 0.045)], [(-0.034, -0.002), (0.030, -0.002), (0.022, -0.024), (0.010, -0.03), (0.016, -0.05), (-0.014, -0.05), (-0.010, -0.03), (-0.028, -0.018)]):
        b.fill(v, white)
        b.line(v, 0.0048, shut=True)
    b.line([(-0.036, 0.003), (0.012, 0.003)], 0.0068)
    b.line([(0.017, 0.036), (0.024, 0.036)], 0.004)


def arrow(b: Brush) -> None:
    b.line([(0.045, 0), (-0.03, 0)], 0.011, RED)
    b.fill([(-0.055, 0), (-0.022, 0.026), (-0.022, -0.026)], RED)


def moon(b: Brush) -> None:
    """Night: stay in."""
    b.fill([(-0.052, -0.055), (0.052, -0.055), (0.052, 0.055), (-0.052, 0.055)], srgb("#27344f", "paint"))
    a, c = oval(0.0, 0.004, 0.034, 0.034, 22, 60, 300), oval(0.013, 0.004, 0.027, 0.029, 18, 72, 288)
    _crescent(b, a, c)
    for x, z in ((0.034, 0.036), (0.03, -0.034), (-0.04, 0.042)):
        b.line([(x - 0.004, z), (x + 0.004, z)], 0.0018, srgb("#d9c27a", "paint"))
        b.line([(x, z - 0.004), (x, z + 0.004)], 0.0018, srgb("#d9c27a", "paint"))


def _crescent(b: Brush, a: Points, c: Points) -> None:
    b.y -= LAID
    u = np.linspace(0, 1, 20)
    even = lambda q: np.stack([np.interp(u, np.linspace(0, 1, len(q)), np.array(q)[:, k]) for k in (0, 1)], -1) * b.k
    o, i = even(a), even(c)
    v = np.vstack([o, i])
    b.p.add(np.c_[v[:, 0], np.full(40, b.y), v[:, 1]], [(k, k + 1, 21 + k, 20 + k) for k in range(19)], "paint", srgb("#d9c27a", "paint"))


def morning(b: Brush) -> None:
    """Hers: a bed, a window with the sun in it."""
    b.fill([(-0.044, 0.004), (0.0, 0.004), (0.0, 0.05), (-0.044, 0.05)], srgb("#8fb0c4", "paint"))
    b.fill(oval(-0.021, 0.026, 0.0115, 0.0115, 18), srgb("#d8a83a", "paint"))
    for q in np.arange(8) * math.pi / 4:
        b.line([(-0.021 + 0.0145 * math.cos(q), 0.026 + 0.0145 * math.sin(q)), (-0.021 + 0.019 * math.cos(q), 0.026 + 0.019 * math.sin(q))], 0.0022, srgb("#d8a83a", "paint"))
    b.line([(-0.044, 0.004), (0.0, 0.004), (0.0, 0.05), (-0.044, 0.05)], 0.0042, shut=True)
    b.fill([(-0.048, -0.034), (0.046, -0.034), (0.046, -0.016), (-0.048, -0.012)], RED)
    b.fill(oval(0.034, -0.009, 0.013, 0.0068), srgb("#dcdad0", "paint"))
    b.line(oval(0.034, -0.009, 0.013, 0.0068), 0.003, shut=True)
    b.line([(-0.05, -0.05), (-0.05, -0.008)], 0.005)
    b.line([(0.05, -0.05), (0.05, 0.012)], 0.005)
    b.line([(-0.05, -0.034), (0.05, -0.034)], 0.005)


def house(b: Brush) -> None:
    b.fill([(-0.036, -0.04), (0.036, -0.04), (0.036, 0.006), (-0.036, 0.006)], srgb("#d9d6cc", "paint"))
    b.fill([(-0.046, 0.006), (0.046, 0.006), (0, 0.046)], RED)
    b.line([(-0.036, 0.006), (-0.036, -0.04), (0.036, -0.04), (0.036, 0.006)], 0.005)
    b.line([(-0.046, 0.006), (0.046, 0.006), (0, 0.046)], 0.005, shut=True)
    b.fill([(-0.008, -0.04), (0.010, -0.04), (0.010, -0.012), (-0.008, -0.012)], BLUE)


def doctor(b: Brush) -> None:
    b.fill([(-0.012, -0.04), (0.012, -0.04), (0.012, 0.04), (-0.012, 0.04)], RED)
    b.fill([(-0.04, -0.012), (0.04, -0.012), (0.04, 0.012), (-0.04, 0.012)], RED)


def flower(b: Brush) -> None:
    """Whoever that was: somebody with a garden."""
    b.line([(0.002, -0.05), (0, 0.004)], 0.0046, GREEN)
    b.line([(0.001, -0.03), (0.018, -0.016)], 0.006, GREEN, taper=True)
    for a in range(6):
        q = math.radians(a * 60)
        b.fill(oval(0.0155 * math.cos(q), 0.02 + 0.0155 * math.sin(q), 0.0105, 0.0105, 14), srgb("#c8641e", "paint"))
    b.fill(oval(0, 0.02, 0.008, 0.008, 12), GOLD)


def uphill(b: Brush) -> None:
    """Where they would go: the small house with the red roof and the blue door, a path, a hill, a large house on it with many windows. One is yellow."""
    b.fill([(-0.056, -0.052), (0.056, -0.052), (0.056, 0.004), *arc(0.02, -0.04, 0.05, 0.048, 44, 150, 12), (-0.056, -0.034)], srgb("#8fa98a", "paint"))
    b.fill([(-0.006, 0.006), (0.050, 0.006), (0.050, 0.044), (-0.006, 0.044)], srgb("#d9d6cc", "paint"))
    b.fill([(-0.011, 0.044), (0.055, 0.044), (0.044, 0.056), (0.0, 0.056)], GREY)
    b.line([(-0.006, 0.006), (0.050, 0.006), (0.050, 0.044), (-0.006, 0.044)], 0.0028, shut=True)
    for i in range(4):
        for j in range(2):
            x, z = 0.001 + 0.0125 * i, 0.027 - 0.0165 * j
            b.fill([(x, z), (x + 0.0075, z), (x + 0.0075, z + 0.011), (x, z + 0.011)], srgb("#e0a828", "paint") if (i, j) == (1, 0) else srgb("#5f6f80", "paint"))
    b.fill([(-0.052, -0.046), (-0.030, -0.046), (-0.030, -0.031), (-0.052, -0.031)], srgb("#d9d6cc", "paint"))
    b.fill([(-0.056, -0.031), (-0.026, -0.031), (-0.041, -0.018)], RED)
    b.fill([(-0.044, -0.046), (-0.037, -0.046), (-0.037, -0.036), (-0.044, -0.036)], BLUE)
    for i, (x, z) in enumerate(bend_((-0.026, -0.043), (-0.004, -0.044), (0.014, -0.030), (0.004, -0.016), (0.018, 0.001))):
        if i % 2 == 0:
            b.fill(oval(x, z, 0.0021, 0.0017, 8), BLACK)


def bend_(*q: tuple[float, float]) -> list[tuple[float, float]]:
    """A path in seventeen dots."""
    t = np.linspace(0, len(q) - 1, 17)
    return [(float(np.interp(s, range(len(q)), [a for a, _ in q])), float(np.interp(s, range(len(q)), [c for _, c in q]))) for s in t]


def dressing(b: Brush, i: int) -> None:
    """What comes first, and what then: a vest, a blouse, a skirt, shoes; as many strokes as its number."""
    if i == 0:
        v = [(-0.022, -0.034), (0.022, -0.034), (0.021, 0.012), (0.013, 0.036), (0.0085, 0.036), (0.007, 0.018), (-0.007, 0.018), (-0.0085, 0.036), (-0.013, 0.036), (-0.021, 0.012)]
        b.fill(v, srgb("#dcdad0", "paint"))
    elif i == 1:
        v = [(-0.020, -0.034), (0.020, -0.034), (0.020, 0.010), (0.036, -0.008), (0.045, 0.002), (0.022, 0.032), (0.008, 0.036), (0, 0.028), (-0.008, 0.036), (-0.022, 0.032), (-0.045, 0.002), (-0.036, -0.008), (-0.020, 0.010)]
        b.fill([(-0.020, -0.034), (0.020, -0.034), (0.022, 0.032), (0, 0.028), (-0.022, 0.032)], BLUE)
        for s in (-1, 1):
            b.fill([(s * 0.020, 0.010), (s * 0.036, -0.008), (s * 0.045, 0.002), (s * 0.022, 0.032)], BLUE)
    elif i == 2:
        v = [(-0.032, -0.036), (0.032, -0.036), (0.015, 0.032), (-0.015, 0.032)]
        b.fill(v, RED)
    else:
        for s in (-1, 1):
            c = s * 0.020
            shoe = [(c - 0.013, -0.026), (c + 0.013, -0.026), (c + 0.0145, -0.008), (c + 0.008, 0.026), (c - 0.008, 0.026), (c - 0.0145, -0.008)]
            b.fill(shoe, OCHRE)
            b.line(shoe, 0.0044, shut=True)
            b.fill(oval(c, 0.012, 0.0058, 0.009, 14), BLACK)
        v = []
    if v:
        b.line(v, 0.0044, shut=True)
    for k in range(i + 1):
        b.line([(-0.046 + 0.0075 * k, 0.040), (-0.046 + 0.0075 * k, 0.050)], 0.0032)


def in_flower(b: Brush, kind: int) -> None:
    """A pot's label: how it looked when it was well."""
    leaf, dye = srgb("#4f8a52", "paint"), (srgb("#c8322a", "paint"), srgb("#d98fa8", "paint"), srgb("#4f8a52", "paint"), srgb("#e0c040", "paint"), srgb("#7a5aa8", "paint"), srgb("#e8e4da", "paint"), srgb("#e07a30", "paint"))[kind % 7]
    for s in (-1, 1):
        b.line([(0, -0.045), (s * 0.018, -0.022), (s * 0.034, -0.004)], 0.012, leaf, taper=True)
    b.line([(0, -0.05), (0, 0.012)], 0.006, leaf)
    if kind % 7 == 2:  # a fern has none
        for j in range(5):
            for s in (-1, 1):
                b.line([(0, -0.03 + 0.016 * j), (s * (0.036 - 0.005 * j), -0.018 + 0.016 * j)], 0.0085, leaf, taper=True)
        return
    for i in range(5 + kind % 3):
        q = i * 2 * math.pi / (5 + kind % 3) + 0.3
        b.fill(oval(0.019 * math.cos(q), 0.026 + 0.019 * math.sin(q), 0.0145, 0.0145, 10), dye)
    b.fill(oval(0, 0.026, 0.0105, 0.0105, 10), GOLD)


def himself(b: Brush) -> None:
    """In pencil first: a head, ears, a cap, round glasses, a moustache. The cap is painted, blue, the brim black; the moustache nearly black under a street lamp, its ends turned up. The eyes are not in it yet."""
    w = 0.0011
    b.line(oval(0, -0.004, 0.032, 0.038, 30), w, PENCIL, shut=True, mat="paper")
    for s in (-1, 1):
        b.line(oval(s * 0.034, -0.004, 0.006, 0.0095, 12, -90 if s > 0 else 90, 90 if s > 0 else 270), w, PENCIL, mat="paper")
        b.line([(s * 0.022, -0.036), (s * 0.026, -0.052), (s * 0.05, -0.06)], w, PENCIL, mat="paper")
    b.line([(0.001, 0.002), (0.005, -0.012), (-0.001, -0.0135)], w, PENCIL, mat="paper")
    b.line([(-0.06, 0.0), (0.06, 0.0)], 0.0005, dim(PENCIL, 1.5), mat="paper")  # what he measured by
    b.line([(0, -0.062), (0, 0.062)], 0.0005, dim(PENCIL, 1.5), mat="paper")
    b.fill([(-0.0345, 0.017), (0.0345, 0.017), (0.0372, 0.025), *arc(0, 0.030, 0.037, 0.0235, 0, 180, 17), (-0.0372, 0.025)], srgb("#2f4c74", "paint"))
    b.fill([*arc(0, 0.0185, 0.0372, 0.0112, 180, 360, 15), *arc(0, 0.0185, 0.0372, 0.0035, 0, 180, 9)[1:-1]], BLACK)
    b.line([(-0.02, 0.041), (-0.006, 0.0465)], 0.003, srgb("#5f7ea6", "paint"), taper=True)
    for s in (-1, 1):
        b.line(oval(s * 0.0135, -0.004, 0.0098, 0.0094, 20), 0.0022, BLACK, shut=True)
        b.line([(s * 0.0235, -0.003), (s * 0.032, 0.0)], 0.0018, BLACK)
        b.fill([(s * 0.0004, -0.0150), (s * 0.0080, -0.0165), (s * 0.0165, -0.0195), (s * 0.0235, -0.0170), (s * 0.0262, -0.0125), (s * 0.0255, -0.0205), (s * 0.0200, -0.0262), (s * 0.0120, -0.0270), (s * 0.0045, -0.0245), (s * 0.0004, -0.0215)], srgb("#4c4d50", "paint"))
        b.line([(s * 0.005, -0.0185), (s * 0.013, -0.0222), (s * 0.0205, -0.0212)], 0.0016, srgb("#9a9c9e", "paint"), taper=True)
    b.line([(-0.0038, -0.002), (0.0038, -0.002)], 0.002, BLACK)


def room_plan(p: Mesh, w: float = 0.42, h: float = 0.52) -> None:
    """Her room from above on squared paper, in pencil: walls, the window, the door and its swing; the bed, the night table, the chest, the chair, the rug, each where the carpet is paler; which picture hangs over what; and all of it measured, in small figures.
    Unfolded: it has been in a pocket. What stands in the plan is tinted, as he would do a sign for a customer."""
    paper, blue = srgb("#d3cfbd", "paper"), srgb("#a9b8bd", "paper")
    fold = lambda x, z: -0.004 * abs(math.sin(math.pi * (x / w + 0.5) * 2)) - 0.003 * abs(math.sin(math.pi * (z / h + 0.5) * 2)) - 0.0004
    xs, zs = np.linspace(-w / 2, w / 2, 9), np.linspace(-h / 2, h / 2, 9)
    v = np.array([(x, fold(x, z), z) for z in zs for x in xs])
    p.add(v, [(j * 9 + i, j * 9 + i + 1, j * 9 + 10 + i, j * 9 + 9 + i) for j in range(8) for i in range(8)], "paper", paper)
    p.add(v + (0, 0.0002, 0), [(j * 9 + 9 + i, j * 9 + 10 + i, j * 9 + i + 1, j * 9 + i) for j in range(8) for i in range(8)], "paper", dim(paper, 0.8))
    b = Brush(p)
    b.y = -0.0088
    for i in range(1, 21):
        x = -w / 2 + w * i / 21
        b.p.poly([(x - 0.0002, b.y, -h / 2 + 0.004), (x + 0.0002, b.y, -h / 2 + 0.004), (x + 0.0002, b.y, h / 2 - 0.004), (x - 0.0002, b.y, h / 2 - 0.004)], "paper", blue)
    for i in range(1, 26):
        z = -h / 2 + h * i / 26
        b.p.poly([(-w / 2 + 0.004, b.y - 0.00005, z - 0.0002), (w / 2 - 0.004, b.y - 0.00005, z - 0.0002), (w / 2 - 0.004, b.y - 0.00005, z + 0.0002), (-w / 2 + 0.004, b.y - 0.00005, z + 0.0002)], "paper", blue)
    # The room is 2.72 by 3.37: a metre is 0.125 here. North is up, as he stood when he drew it, with his back to the street.
    k, ox, oz = 0.125, -0.17, -0.2
    q = lambda x, y: (ox + (x + 6.82) * k, oz + (y - 0.18) * k)
    ink = srgb("#3a3836", "paper")
    line = lambda pts, wide=0.0016, tint=ink: b.line([q(*c) for c in pts], wide, tint, mat="paper")
    for t in ((-6.80, 1.32, -4.92, 2.30, "#c9a24a"), (-6.80, 2.38, -6.38, 2.80, "#a9855a"), (-4.56, 1.10, -4.12, 2.16, "#a9855a"), (-6.0, 0.62, -5.4, 1.18, "#8fa98a")):
        b.y -= LAID
        c = [q(t[0], t[1]), q(t[2], t[1]), q(t[2], t[3]), q(t[0], t[3])]
        b.p.poly([(x, b.y, z) for x, z in c], "paper", srgb(t[4], "paper"))
        line([(t[0], t[1]), (t[2], t[1]), (t[2], t[3]), (t[0], t[3]), (t[0], t[1])], 0.0011)
    line([(-6.40, 1.32), (-6.40, 2.30)], 0.0009)  # the pillow's end
    for a in ([(-5.15, 3.55), (-6.82, 3.55), (-6.82, 0.18), (-6.125, 0.18)], [(-4.775, 0.18), (-4.1, 0.18), (-4.1, 3.55), (-4.35, 3.55)]):
        line(a, 0.0036)
    for y in (0.13, 0.23):
        line([(-6.125, y), (-4.775, y)], 0.0009)
    line([(-4.35, 3.55), (-4.35, 2.75)], 0.0012)
    line([(-4.35 - 0.8 * math.sin(t), 3.55 - 0.8 * math.cos(t)) for t in np.linspace(0, math.pi / 2, 10)], 0.0007)
    for (x0, y0), (x1, y1), text in (((-6.82, -0.12), (-4.1, -0.12), "8.11"), ((-3.86, 0.18), (-3.86, 3.55), "11.1"), ((-6.80, 1.2), (-4.92, 1.2), "6.2"), ((-6.82, 2.95), (-6.38, 2.95), "17"), ((-4.72, 1.1), (-4.72, 2.16), "3.6")):
        line([(x0, y0), (x1, y1)], 0.0006)
        m = q((x0 + x1) / 2, (y0 + y1) / 2)
        with at(p, (m[0], 0, m[1])), at(p, roll=0 if y0 == y1 else -90):
            write(p, text, 0, 0.003, 0.0075, ink, b.y - 0.0002, 0.12, 0.05, None, "paper", True)
    for number, (x, y) in enumerate(((-6.33, 3.49), (-6.76, 1.98), (-6.76, 2.42), (-6.76, 0.97), (-4.16, 1.97)), 1):  # a small cross where each picture hung, and its number, the same as beside its nail
        for d in ((0.05, 0.05), (0.05, -0.05)):
            line([(x - d[0], y - d[1]), (x + d[0], y + d[1])], 0.0011, srgb("#a83a2c", "paper"))
        c = q(x + (0.13 if x < -5 else -0.13), y - 0.05)
        write(p, str(number), c[0], c[1], 0.0085, srgb("#a83a2c", "paper"), b.y - 0.0003, 0.13, 0.05, None, "paper", True)
