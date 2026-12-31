"""His voice: a flat cassette recorder of 1974 on the kitchen's worktop, its plug in the same clockwork timer as the lamp. The key for playing has been down for a year; whenever the bulb burns, the tape runs."""

from __future__ import annotations

import math

import dacards as cards
import numpy as np
from dafit import HIGH
from forms import bend, loops, oblong, raise_
from kit import PLAIN, Asset, Mesh, srgb
from small import cable
from things import at, dim, quad
from walls import on

CASE, GRILLE, STEEL_KEY = srgb("#8f8878", "plastic"), srgb("#3a3733", "plastic"), srgb("#b9b5a8", "plastic")
VOID = (0.012, 0.011, 0.011, 0)
W, D, H = 0.066, 0.122, 0.047
"""Half its width, half its length, its height."""
SPOT = (2.585, -0.300)
"""Where it stands: x of the plan, and how far before the back wall's face (y 3.55)."""


def answering(a: Asset, name: str, since: int, does: str, when: str, room: float = 0.0002, **more: object) -> None:
    """Hands whatever was built since `since` (len(p.verts) before it) over to a deed, in a box that holds just that. In this house nobody's hand changes anything: only light, draught, snow, drying and the tape."""
    v = np.vstack(a.near.verts[since:])
    a.piece(name, (v.min(0) - room).tolist(), (v.max(0) + room).tolist(), does, when, **more)


def morning(b: cards.Brush) -> None:
    """On the cassette a sun, half up: what one says when somebody wakes."""
    b.fill([*cards.arc(0, -0.012, 0.022, 0.022, 0, 180, 13)], cards.GOLD)
    for i in range(5):
        q = math.radians(30 + 30 * i)
        b.line([(0.028 * math.cos(q), -0.012 + 0.028 * math.sin(q)), (0.037 * math.cos(q), -0.012 + 0.037 * math.sin(q))], 0.0036, cards.GOLD)
    b.line([(-0.05, -0.0125), (0.05, -0.0125)], 0.0034, cards.BLACK)


def recorder(p: Mesh) -> None:
    """Lying on its back, keys toward whoever stands before it (-y): five of them, a speaker behind slots, a lid with a window over the cassette, a handle pushed in."""
    f = lambda x0, y0, x1, y1, r, z: raise_(oblong(x0, y0, x1, y1, r, 5), z)
    ring = lambda g, z: f(-W + g, -D + g, W - g, D - g, 0.011 - g * 0.5, z)
    loops(p, [ring(0.004, 0.003), ring(0.0008, 0.006), ring(0.0, 0.012), ring(0.0, 0.020)], "plastic", dim(CASE, 0.6), cap=True, first=True)
    loops(p, [ring(0.0, 0.020), ring(0.0008, 0.0206), ring(0.0008, 0.0216), ring(0.0, 0.0222), ring(0.0, H - 0.007), ring(0.0014, H - 0.0025), ring(0.005, H)], "plastic", CASE, cap=True)
    for x in (-0.05, 0.05):
        for y in (-0.10, 0.10):
            p.lathe([(0.007, -0.0002), (0.007, 0.0034)], "rubber", 14, (x, y, 0), PLAIN)
    # The speaker, farthest from the keys: a sunk field of slots
    loops(p, [f(-0.056, 0.030, 0.056, 0.112, 0.006, H + 0.0002), f(-0.055, 0.031, 0.055, 0.111, 0.005, H + 0.0012), f(-0.053, 0.033, 0.053, 0.109, 0.004, H + 0.0012), f(-0.0525, 0.0335, 0.0525, 0.1085, 0.004, H + 0.0004)], "metal", dim(STEEL_KEY, 0.9))
    p.poly(f(-0.0525, 0.0335, 0.0525, 0.1085, 0.004, H + 0.0004), "plastic", VOID)
    for i in range(12):
        y = 0.0375 + 0.0061 * i
        p.tube([(-0.0525, y, H + 0.0007), (0.0525, y, H + 0.0007)], 0.0017, "plastic", 8, GRILLE, caps=False)
    # The lid over the cassette, a window in it; behind the window the cassette, and on that a small card he painted
    y0, y1 = -0.066, 0.022
    loops(p, [f(-0.056, y0, 0.056, y1, 0.005, H), f(-0.0555, y0 + 0.0005, 0.0555, y1 - 0.0005, 0.0045, H + 0.0026), f(-0.054, y0 + 0.002, 0.054, y1 - 0.002, 0.004, H + 0.0034), f(-0.047, y0 + 0.009, 0.047, y1 - 0.009, 0.003, H + 0.0034), f(-0.0465, y0 + 0.0095, 0.0465, y1 - 0.0095, 0.003, H + 0.0008)], "plastic", dim(CASE, 0.82))
    p.poly(f(-0.0465, y0 + 0.0095, 0.0465, y1 - 0.0095, 0.003, H + 0.0008), "plastic", srgb("#4a4844", "plastic"))
    with at(p, (0, (y0 + y1) / 2, 0)):
        for x in (-0.021, 0.021):  # two hubs, six teeth each
            p.lathe([(0.0078, H + 0.0009), (0.0074, H + 0.0017), (0.0052, H + 0.0017), (0.0049, H + 0.0009)], "plastic", 20, (x, -0.012, 0), srgb("#cfcabb", "plastic"))
            for k in range(6):
                q = k * math.pi / 3 + 0.2
                p.tube([(x + 0.0051 * math.cos(q), -0.012 + 0.0051 * math.sin(q), H + 0.0013), (x + 0.0030 * math.cos(q), -0.012 + 0.0030 * math.sin(q), H + 0.0013)], 0.0007, "plastic", 5, srgb("#cfcabb", "plastic"))
        with at(p, (0, 0.0135, H + 0.0011), pitch=-90):
            quad(p, -0.040, -0.0125, 0.040, 0.0125, "paper", cards.CARD, 0)
            morning(cards.Brush(p, 0.44))
    p.clear(points=[tuple(q) for q in f(-0.0468, y0 + 0.0092, 0.0468, y1 - 0.0092, 0.003, H + 0.0030)])
    # Five keys over its front edge; the one for playing is down, and he put a dot of green on it so that she would find it
    names = [(-0.0480, "#b9b5a8"), (-0.0245, "#b9b5a8"), (0.0, "#b9b5a8"), (0.0245, "#b9b5a8"), (0.0480, "#a8483a")]
    p.poly(f(-0.0615, -0.1175, 0.0615, -0.0745, 0.003, H + 0.0003), "plastic", VOID)
    for i, (x, dye) in enumerate(names):
        down = i == 2
        z = H + (0.0022 if down else 0.0078)
        a, b, c, d = x - 0.0112, -0.1165, x + 0.0112, -0.0755
        loops(p, [f(a, b, c, d, 0.002, H + 0.0002), f(a, b, c, d, 0.002, z - 0.0012), f(a + 0.0005, b + 0.0005, c - 0.0005, d - 0.0005, 0.002, z - 0.0003), f(a + 0.0016, b + 0.0016, c - 0.0016, d - 0.0016, 0.0016, z)], "plastic", srgb(dye, "plastic"), cap=True)
        if down:
            p.poly([(x + 0.0042 * math.cos(q), -0.096 + 0.0042 * math.sin(q), z + 0.0004) for q in np.arange(16) * math.pi / 8], "paint", cards.GREEN)
    # The handle, folded against its far end
    p.tube(bend([(-W + 0.010, D - 0.002, 0.030), (-W + 0.010, D + 0.010, 0.030), (-0.040, D + 0.016, 0.030), (0.040, D + 0.016, 0.030), (W - 0.010, D + 0.010, 0.030), (W - 0.010, D - 0.002, 0.030)], 4), 0.0052, "plastic", 10, GRILLE)


def tape(a: Asset) -> None:
    """The recorder on the worktop beside the way to the back room, squared to its edge; a pilot lamp that is on while the timer gives; a lead over the edge and down to the timer."""
    p = a.near
    with on(p, "N", 0, 3.55):
        with at(p, (*SPOT, HIGH + 0.0004)):
            recorder(p)
            c = (0.0500, 0.0262, H)  # between lid and grille
            p.lathe([(0.0056, 0.0001), (0.0056, 0.0014), (0.0048, 0.0018), (0.0045, 0.0003)], "metal", 18, c, STEEL_KEY)
            p.lathe([(0.0045, 0.0003), (0.0004, 0.0005)], "plastic", 18, c, srgb("#4a1310", "plastic"))
            since = len(p.verts)
            p.lathe([(0.0026, 0.0010), (0.0021, 0.0024), (0.0012, 0.0030), (0.0003, 0.0032)], "lit", 18, c, (1.0, 0.10, 0.04, 0.55))
            answering(a, "tape_lamp", since, "burns", "lit:dark")
            a.sound("tape", (0, 0.07, H))
            back = [p.world((-W + 0.001, 0.085, 0.013)), p.world((-W - 0.030, 0.088, 0.010))]
        edge = [(2.352, -0.205, HIGH + 0.0045), (2.345, -0.200, HIGH - 0.012), (2.330, -0.120, HIGH - 0.16), (2.322, -0.045, 0.62), (2.318, -0.030, 0.45), (2.325, -0.031, 0.36)]
        m = np.linalg.inv(p.frames[-1])
        ends = [m[:3, :3] @ q + m[:3, 3] for q in back]
        cable(p, [*ends, *edge, (2.312, -0.031, 0.318)], 0.0026, srgb("#2a2723", "plastic"), 8, 6)
        # Its plug in the timer's flank
        p.bevel_box((2.2965, -0.044, 0.290), (2.3185, -0.018, 0.316), 0.003, "plastic", srgb("#2a2723", "plastic"))


__all__ = ["answering", "tape"]
