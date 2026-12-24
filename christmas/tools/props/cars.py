"""Cars of about 1985 to 2001, nobody's make, after a night of snow. The middle of the car stands on the origin, nose toward -y.

A body is two outlines seen from the side (what is under the windows, what is above) given width, bent round at the ends and rounded together. Its windows, wheel arches and lamps are real openings
in that metal, each finished with a moulding swept along its exact outline (car_parts.py), so nothing seen up close hangs on how finely the metal itself is cut into faces. Behind the windows
stands a cabin (car_cabin.py); on top lies one night's load of snow (car_snow.py). Glass is the asset's `pane`; without it, rime at its edges says where it is.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import car_cabin as cabin
from car_parts import (
    Body,
    Round,
    bank,
    block,
    curved,
    ease,
    fill,
    frost,
    gap,
    heap,
    pillow,
    polish,
    put,
    ribbon,
    rim,
    rod,
    round_the,
    sheet,
    skin,
    within,
)
from car_snow import load
from shape import (
    Array,
    Asset,
    Coat,
    Field,
    Fine,
    Fn,
    Sculpt,
    blender,
    both,
    clay,
    every,
    lay,
    np,
    plain,
    rgb,
    soft,
)

Line = list[tuple[float, ...]]
"""Corners (a, b, how far rounded): (z toward the nose, y up) from the side, (x, y) from ahead or behind, half of it; (s, y) round nose and tail, s along the metal from the middle."""


@dataclass
class Car:
    length: float
    wide: float
    """Half the width at the widest."""
    low: Line
    cabin: Line
    color: str
    axles: tuple[float, float]
    wheel: float = 0.315
    arch: float = 1.19
    """Wheel openings, against the tyre."""
    belt: float = 0.9
    roof: float = 0.0
    """Half the width at the roof; the belt's height is where the cabin starts to lean in."""
    bow: tuple[float, float] = (0.16, 0.10)
    """How far nose and tail are rounded in plan."""
    soft: float = 0.07
    taper: float = 0.035
    flare: float = 0.008
    crown: float = 0.045
    """How much bonnet and roof fall away from the middle to their sides."""
    crease: tuple[float, float] = (0.72, 0.014)
    """A pressed line along the flank: its height, and how far it stands out."""
    windows: list[Line] = field(default_factory=list)
    sail: Line | None = None
    """The black corner ahead of the front window that the mirror stands on."""
    pillars: tuple[float, float] | None = None
    """Between these (z) the posts between the side windows are black."""
    screen: Line = field(default_factory=list)
    """Half of the windscreen, (x, y)."""
    back: Line = field(default_factory=list)
    lamps: list[tuple[Line, str]] = field(default_factory=list)
    """Round the nose: outline and what: head, amber, red, white, grille, slot, chrome."""
    tails: list[tuple[Line, str]] = field(default_factory=list)
    doors: list[Line] = field(default_factory=list)
    lids: list[tuple[Line, str]] = field(default_factory=list)
    """Other panel gaps: from the side ("side") or from behind ("back") or ahead ("front")."""
    rail: tuple[float, float, float] | None = None
    """What a sliding door runs in: its height, from z, to z."""
    bumper: tuple[float, float, str] = (0.36, 0.54, "body")
    """From, to, and chrome, grey or body."""
    moulding: tuple[float, float, str] | None = None
    """Along the flank: middle, width, and chrome or a colour."""
    skirt: tuple[float, str] | None = None
    """Everything lower than this in another colour."""
    wood: Line | None = None
    vinyl: str | None = None
    chrome_edge: bool = False
    hub: str = "disc"
    bed: tuple[float, float, float] | None = None
    """A pickup's: from z, to z, floor."""
    handles: tuple[list[tuple[float, float]], str] = ((), "chrome")
    mirror: tuple[float, float, str] = (0.9, 1.0, "body")
    """Where it stands on the flank (z, y), and its shell."""
    plate: float = 0.72
    # --- Within
    fire: float = 1.0
    rear: float | None = None
    """Where the cabin ends; None: at its tail."""
    shelf: tuple[float, float] | None = None
    """Behind this z the cabin has its floor at this height."""
    floor: float = 0.33
    dash: float = 0.46
    driver: float = 0.36
    cloth: str = "#4a4f5c"
    hard: str = "#4a4d55"
    roofing: str = "#a8a59c"
    rim: str = "#1c1c1f"
    spokes: tuple[int, ...] = (0, 180, 270)
    cards: list[tuple[float, float, str]] = field(default_factory=list)
    seats: Callable[[Fine, Car, bool], None] | None = None
    things: Callable[[Fine, Car, Body, bool, tuple[float, float, float]], None] | None = None
    # --- The night's weather
    slid: float = 0.5
    """How much of the windscreen the snow has left."""
    wiped: bool = False
    """Driven this evening: the wipers' two fans are clear, frozen slush lies round them."""
    swept: float = 0.0
    """How much of the rear window a sleeve has cleared."""
    brushed: list[tuple[float, float, float, float]] = field(default_factory=list)
    """Where a hand or a brush has been through the snow: x, z and half sizes."""
    lifted: bool = False
    """Wipers stood up off the glass before the snow came."""
    frost: float = 0.6
    snow: float = 0.11
    seed: int = 0

    @property
    def half(self) -> float:
        return self.length / 2

    @property
    def roof_y(self) -> float:
        return max(p[1] for p in self.cabin)

    @property
    def middle(self) -> float:
        return sum(p[0] for p in self.cabin) / len(self.cabin)


CHROME = (0.48, 0.48, 0.48, 0.0)
BLACK = (0.42, 0.42, 0.42, 0.0)
"""On rubber."""


def most(a: Array, b: Array, k: float) -> Array:
    e = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + e * e * k * 0.25


def bent(c: Car, x: Array, z: Array) -> Array:
    """z as if the car's ends were cut off straight."""
    t = np.clip(np.abs(z) / c.half, 0, 1.2)
    return z + np.sign(z) * np.where(z > 0, c.bow[0], c.bow[1]) * (np.abs(x) / c.wide) ** 2.4 * t**2


def width(c: Car, y: Array, z: Array) -> Array:
    """Half the width at a height."""
    tuck = 0.05 * np.clip((0.45 - y) / 0.25, 0, 1) ** 1.5 + 0.022 * np.clip((y - 0.62) / 0.3, 0, 1) ** 2
    lean = np.clip((y - c.belt) / (c.roof_y - c.belt), 0, 1.1)
    ends = c.taper * np.clip(np.abs(z) / c.half, 0, 1) ** 4
    at, out = c.crease
    tuck = tuck + out - out * np.clip(1 - np.where(y > at, (y - at) / 0.14, (at - y) / 0.34), 0, 1) ** 1.3
    for az in c.axles:
        tuck = tuck - c.flare * np.exp(-(((np.hypot(np.maximum(y - c.wheel, 0), z - az) - c.wheel * c.arch) / 0.055) ** 2)) * (y < c.belt)
    return c.wide - tuck - ends - (c.wide - 0.022 - c.roof) * (0.75 * lean + 0.25 * lean**2)


def sculpt(c: Car, h: float = 0.016) -> Field:
    half, top = c.half, c.roof_y
    s = Sculpt((-c.wide - 0.09, 0.1, -half - 0.1), (c.wide + 0.09, top + 0.08, half + 0.1), h)
    x, y, z = (np.broadcast_to(v, s.shape) for v in s.axes())
    zz = bent(c, x, z)
    # Sheet metal is never flat: bonnet, roof and boot are highest along the middle.
    yy = y + c.crown * (np.abs(x) / c.wide) ** 2.2 * np.clip((y - 0.62) / 0.2, 0, 1)

    def side(line: Line) -> Array:
        # On a table of (y, z), read off at the bent z: an outline is dear to work out for every cell.
        fn = within(curved(line, 9))
        tz, ty = np.arange(-half - 0.4, half + 0.4, h), s.axes()[1].ravel()
        gz, gy = np.meshgrid(tz, ty)
        t = fn(np.stack([gz.ravel(), gy.ravel()], -1)).reshape(gz.shape)
        g, e = np.clip((zz - tz[0]) / h, 0, len(tz) - 1.001), np.clip((yy - ty[0]) / h, 0, len(ty) - 1.001)
        i, j = g.astype(int), e.astype(int)
        u, w = g - i, e - j
        return (t[j, i] * (1 - u) + t[j, i + 1] * u) * (1 - w) + (t[j + 1, i] * (1 - u) + t[j + 1, i + 1] * u) * w
    w = width(c, y, z)
    low, cab = most(side(c.low), np.abs(x) - w, c.soft), most(side(c.cabin), np.abs(x) - w, c.soft * 1.3)
    k = 0.03
    e = np.maximum(k - np.abs(low - cab), 0) / k
    f = np.minimum(low, cab) - e * e * k * 0.25
    a, b, kind = c.bumper
    if kind != "chrome":  # Of one piece with the body, standing proud of it.
        bar = most(most(np.abs(y - (a + b) / 2) - (b - a) / 2, np.abs(x) - w - 0.016, 0.05), np.abs(zz) - half - 0.004, 0.06)
        f = np.minimum(f, np.maximum(bar, half - 0.42 - np.abs(zz)))
    if c.bed:
        z0, z1, floor = c.bed
        f = np.maximum(f, -np.maximum(np.maximum(np.abs(x) - c.wide + 0.09, np.maximum(z0 - z, z - z1)), floor - y))
    s.f = f.astype(np.float32)
    return s.field()


# --- Openings, gaps and paint
class Plan:
    """Every outline on a car, ready both to be cut (functions of places) and to be followed (lines on the metal)."""

    def __init__(self, c: Car, f: Field) -> None:
        self.c = c
        self.body = b = Body(f, c.half, c.wide, c.bow)
        self.nose, self.tail = Round(b, 1, 0.25, 1.08 if c.bed else 0.98), Round(b, -1, 0.25, 1.15)
        self.side = [curved(w, 0.24, 4) for w in c.windows]
        self.mids = [w.mean(0) for w in self.side]
        self.fore, self.aft = self.whole(c.screen), self.whole(c.back)

    @staticmethod
    def whole(half: Line) -> Array:
        """Both halves of something that lies across the middle."""
        return curved([*[(-p[0], *p[1:]) for p in half[::-1] if p[0] > 0], *[p for p in half if p[0] > 0]], 0.17)

    def off(self, p: Array) -> Array:
        """Negative on the outer skin; a pickup's bed has a wall of its own within that."""
        c = self.c
        out = 0.45 - np.abs(p[:, 0])
        return out if not c.bed else np.where(p[:, 2] < c.bed[1] + 0.04, np.maximum(out, np.minimum(c.wide - 0.065 - np.abs(p[:, 0]), p[:, 2] - c.bed[0] + 0.03)), out)

    def flat(self, p: Array) -> Array:
        return np.stack([bent(self.c, p[:, 0], p[:, 2]), p[:, 1]], -1)

    def flank(self, line: Array, off: float = 0.42) -> Fn:
        own = within(line)
        return lambda p: np.maximum(own(self.flat(p)), off - np.abs(p[:, 0]))

    def across(self, line: Array, sign: int) -> Fn:
        """Windscreen or rear window: what of the cabin looks forward or back."""
        own, c = within(line), self.c
        # Only the glass itself, not a wall that happens to lie behind it.
        lo, hi = line[:, 1].min(), line[:, 1].max()
        mid = self.body.end(np.array([[0.0, lo], [0.0, hi]]), sign)
        at = lambda y: mid[0, 2] + (y - lo) / (hi - lo) * (mid[1, 2] - mid[0, 2])
        return lambda p: np.maximum(own(p[:, :2]), np.abs(sign * (at(p[:, 1]) - bent(c, p[:, 0], p[:, 2]))) - 0.24)

    def round(self, line: Array, sign: int) -> Fn:
        own, r, c = within(line), self.nose if sign > 0 else self.tail, self.c
        return lambda p: np.maximum(np.maximum(own(r.of(p)), c.half - 1.0 - sign * p[:, 2]), self.off(p) if c.bed and sign < 0 else -9)

    def arch(self, az: float, grow: float = 0.0) -> Fn:
        c = self.c
        r = c.wheel * c.arch + grow
        return lambda p: np.maximum(np.where(p[:, 1] > c.wheel, np.hypot(p[:, 1] - c.wheel, p[:, 2] - az), np.abs(p[:, 2] - az)) - r, self.off(p))


def coats(c: Car, plan: Plan, far: bool) -> list[Coat]:
    out: list[Coat] = []
    if c.skirt:
        out.append(Coat(lambda p, y=c.skirt[0]: p[:, 1] - y, "car", rgb(c.skirt[1], "car"), 0.09, tag="body"))
    if c.vinyl:
        out.append(Coat(lambda p: np.maximum(c.belt + 0.03 - p[:, 1], p[:, 2] - 0.75), "cloth_plain", rgb(c.vinyl, "cloth_plain"), 0.09))
    if c.wood:
        out.append(Coat(plan.flank(curved(c.wood, 0.2), c.wide * 0.8), "oak", (0.40, 0.33, 0.29), 0.09, tag="wood"))
    a, b, kind = c.bumper
    if kind not in ("body", "chrome"):
        out.append(Coat(every(lambda p: np.abs(p[:, 1] - (a + b) / 2) - (b - a) / 2 - 0.006, lambda p: c.half - 0.42 - np.abs(bent(c, p[:, 0], p[:, 2]))), "plastic", rgb(kind), 0.09, tag="low"))
    out.append(Coat(lambda p: p[:, 1] - 0.225, "rubber", (0.4, 0.4, 0.4), 0.12))
    if c.pillars:
        lo, hi = min(w[:, 1].min() for w in plan.side), max(w[:, 1].max() for w in plan.side)
        out.append(Coat(lambda p, a=c.pillars[0], b=c.pillars[1]: np.max([lo + 0.01 - p[:, 1], p[:, 1] - hi + 0.02, a - p[:, 2], p[:, 2] - b, 0.45 - np.abs(p[:, 0])], 0), "rubber", (0.55, 0.55, 0.58), 0.12))
    if c.sail:
        out.append(Coat(plan.flank(curved(c.sail, 0.2)), "rubber", (0.55, 0.55, 0.58), 0.09))
    if not far:
        for line in c.doors:
            out.append(gap(within_side(plan, curved(line, 0.3)), plan.off))
        if c.rail:
            out.append(gap(lambda p: p[:, 1] - c.rail[0], lambda p: np.max([plan.off(p), p[:, 2] - c.rail[1], c.rail[2] - p[:, 2]], 0), 0.007))
        if c.bed:  # The bed is bolted on behind the cab.
            out.append(gap(lambda p: p[:, 2] - c.bed[1] - 0.072, lambda p: np.maximum(np.maximum(plan.off(p), p[:, 1] - c.belt + 0.01), p[:, 2] - c.bed[1] - 0.2), 0.006))
        for line, where in c.lids:
            if where == "side":
                out.append(gap(within_side(plan, curved(line, 0.3)), plan.off))
            elif where == "top":
                own = within(plan.whole(line))
                out.append(gap(lambda p, own=own: own(p[:, [0, 2]]), lambda p: 0.55 - p[:, 1]))
            else:
                own = within(plan.whole(line))
                sign = 1 if where == "front" else -1
                out.append(gap(lambda p, own=own: own(p[:, :2]), lambda p, sign=sign: c.half - (0.08 if c.bed else 0.8) - sign * p[:, 2]))
        if kind != "chrome":
            out.append(gap(lambda p: p[:, 1] - b - 0.012, lambda p: c.half - 0.42 - np.abs(bent(c, p[:, 0], p[:, 2])), 0.003))
    for many, sign in ((c.lamps, 1), (c.tails, -1)):
        for line, what in many:
            fn = plan.round(curved(line, 0.2), sign)
            if what == "chrome":
                out.append(Coat(fn, "chrome", CHROME, 0.075, tag="chrome"))
            elif far and what != "head":
                out.append(Coat(fn, *LOOK[what], 0.075, tag="lens" if what in ("amber", "red", "white") else ""))
            elif far:
                out.append(Coat(fn, *LOOK[what], 0.075, tag="lens"))
            else:
                out.append(Coat(fn, "rubber", BLACK, 0.07, tag="hole"))
    for az in c.axles:
        out.append(Coat(plan.arch(az), "rubber", BLACK, 0.08, tag="hole"))
    for w in plan.side:
        out.append(Coat(plan.flank(w), "rubber", BLACK, 0.08, tag="hole"))
    for w, sign in ((plan.fore, 1), (plan.aft, -1)):
        out.append(Coat(plan.across(w, sign), "rubber", BLACK, 0.09, tag="hole"))
    return out


def within_side(plan: Plan, line: Array) -> Fn:
    own = within(line)
    return lambda p: own(plan.flat(p))


LOOK = {"head": ("car", (0.55, 0.55, 0.56)), "amber": ("plastic", rgb("#c8641a")), "red": ("plastic", rgb("#9a1414")), "white": ("plastic", rgb("#b9b6ae")), "grille": ("rubber", (0.5, 0.5, 0.5)),
        "slot": ("rubber", (0.35, 0.35, 0.35))}


def wash(c: Car) -> Callable[[Array, Array, Array, list[str]], Array]:
    """What runs from one tone into another. The page gives paint and chrome only a faint mirror, so the big shapes a car shows at night are painted on by which way each spot looks:
    down and out it shows the snow, level the black line of the far side, up the sky. Then salt from the road, thick low down and in fans behind the wheels."""
    salt = np.array(rgb("#6a6862", "car"))

    def fn(p: Array, n: Array, tint: Array, tags: list[str]) -> Array:
        tag, up = np.array(tags), n[:, 1]
        out = tint.copy()
        world = 0.44 + 0.95 * ease(0.02, -0.16, up) + 0.6 * ease(0.05, 0.42, up)
        body = np.isin(tag, ("", "body"))
        out[body] *= (0.25 + 0.75 * world)[body, None] * 1.05
        out[tag == "wood"] *= (0.62 + 0.38 * world)[tag == "wood", None]
        a, b = p[:, 2] + 0.6 * p[:, 0], p[:, 1]
        creep = 0.6 * np.sin(a * 9.1 + 2.1 * np.sin(b * 7.3)) * np.cos(b * 8.7 + a * 2.2) + 0.4 * np.sin(a * 23.7 + b * 17.0)
        high = 0.38 + sum(0.30 * np.exp(-(((p[:, 2] - az + c.wheel * 1.35) / 0.3) ** 2)) for az in c.axles) + 0.05 * creep
        much = 0.72 * np.clip((high - p[:, 1]) / 0.26, 0, 1) + 0.10 * np.clip((c.belt - p[:, 1]) / 0.3, 0, 1)
        dusty = body | np.isin(tag, ("wood", "low"))
        out[dusty] = out[dusty] * (1 - much[dusty, None]) + salt * much[dusty, None]
        return out
    return fn


# --- What finishes the openings
def seals(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """Rubber and chrome round every window, down to the glass and on through the thickness of the door."""
    b = plan.body
    for line, sign in [(w, 0) for w in plan.side] + [(plan.fore, 1), (plan.aft, -1)]:
        if far:
            line = line[::2]
        for mirrored in ((1, -1) if sign == 0 else (1,)):
            p = b.flank(line) if sign == 0 else b.end(line, sign)
            p, n = round_the(b, p)
            if mirrored < 0:
                p, n = (p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1]
            deep = 0.062 if sign == 0 else 0.055
            if far:
                ribbon(m, p, n, [(0.016, 0.003), (-0.006, 0.004), (-0.006, -deep)], "chrome" if c.chrome_edge else "rubber", (0.3, 0.3, 0.3, 0) if c.chrome_edge else BLACK)
                continue
            if c.chrome_edge:
                ribbon(m, p, n, [(0.017, -0.002), (0.010, 0.007), (0.004, 0.003)], "chrome", (0.42, 0.42, 0.42, 0))
                ribbon(m, p, n, [(0.004, 0.003), (-0.007, -0.014)], "rubber", BLACK)
            else:
                ribbon(m, p, n, [(0.013, -0.002), (0.006, 0.005), (-0.006, 0.001), (-0.007, -0.014)], "rubber", BLACK)
            ribbon(m, p, n, [(-0.007, -0.014), (0.002, -deep)], "plastic", cabin.shade(plain(c.hard), 0.6))


def dome(plan: Plan, line: Array, sign: int, nu: int, nv: int, sink: float, bulge: float) -> Array:
    """A lens filling an outline, bulging in its middle."""
    r = plan.nose if sign > 0 else plan.tail
    q = fill(line, nu, nv)
    p = r.at(q)
    d = np.clip(-within(line)(q.reshape(-1, 2)).reshape(q.shape[:2]) / 0.03, 0, 1)
    return p + plan.body.normal(p) * (bulge * (1 - (1 - d) ** 2) - sink)[..., None]


def lamps(m: Fine, c: Car, plan: Plan) -> None:
    """Dark gap, rim, and behind it a dish with its bulb or a ribbed lens; grilles lie in a box of their own."""
    b = plan.body
    rng = np.random.default_rng(c.seed + 9)
    for many, sign in ((c.lamps, 1), (c.tails, -1)):
        r = plan.nose if sign > 0 else plan.tail
        for corners, what in many:
            if what == "chrome":
                continue
            line = curved(corners, 0.2, 3 if what == "head" else 2)
            middle = line[:, 0].min() < 0.001
            if middle:
                line = plan.whole(corners)
            for side in ((1,) if middle else (1, -1)):
                p, n = round_the(b, r.at(line))
                if side < 0:
                    p, n = (p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1]
                at, face = p.mean(0), n.mean(0)
                face = face / np.linalg.norm(face)
                turn = lambda q, side=side: q * (side, 1, 1)
                if what in ("grille", "slot"):
                    ribbon(m, p, n, [(0.012, -0.002), (0.009, 0.007), (0.0, 0.007), (-0.004, 0.0)], *(("chrome", (0.4, 0.4, 0.4, 0)) if c.chrome_edge and what == "grille" else ("rubber", BLACK)))
                    ribbon(m, p, n, [(-0.004, 0.0), (0.0, -0.07)], "rubber", (0.3, 0.3, 0.3, 0))
                    q = dome(plan, line, sign, 8, 2, 0.065, 0.0)
                    sheet(m, q, "rubber", (0.16, 0.16, 0.16, 0), flip=sign < 0)
                    continue
                ribbon(m, p, n, [(0.006, -0.003), (0.004, 0.0015), (-0.002, 0.0005), (-0.003, -0.012)], "rubber", (0.4, 0.4, 0.4, 0))
                if what == "head":
                    mid = at - face * 0.075
                    inner = p + (at - p) * 0.035
                    rows, tints = [], []
                    for u, d in ((1.0, 0.004), (0.97, 0.014), (0.70, 0.054), (0.25, 0.074)):
                        rows.append(at + (inner - at) * u - face * d)
                        # Lower half of the dish throws back the sky, upper half the snow in front.
                        h = np.clip((inner[:, 1] - at[1]) / max(np.ptp(inner[:, 1]) / 2, 1e-3), -1, 1)
                        tints.append(np.clip(0.50 + 0.42 * h * u + 0.16 * np.sin(np.arange(len(p)) * 1.9), 0.08, 0.8))
                    t = np.array(tints)
                    sheet(m, np.array(rows), "car", np.stack([t, t, t * 1.02, t * 0], -1).clip(0, 1), loop=True)
                    pillow(m, mid + face * 0.03, (0.016, 0.016, 0.03), "plastic", plain("#d8d4c4"), 1.0, nu=8, nv=5)
                    wide = np.ptp(np.linalg.norm((p - at)[:, [0, 2]], axis=1) * np.sign(p[:, 0] - at[0]))
                    # The glass is pressed in upright flutes: thin bright ridges are all that shows of it.
                    q = fill(line[:, ::-1], 1, max(5, round(wide / 0.036)))[1:-1]
                    for row in q:
                        e = turn(r.at(row[:, ::-1] + ((0, 0.006), (0, -0.006))))
                        w = np.array([0.0012, 0, 0])
                        k = e - face * 0.004
                        f = [(0, 1, 2, 3)] if sign > 0 else [(3, 2, 1, 0)]
                        put(m, np.array([k[0] - w, k[0] + w, k[1] + w, k[1] - w]), f, "chrome", (0.6, 0.6, 0.6, 0), smooth=False)
                    i = np.argsort(p[:, 1])[: max(3, len(p) // 3)]
                    i = i[np.argsort(p[i, 0])]
                    bank(m, p[i] - face * 0.012, np.tile(face, (len(i), 1)), 0.02 * np.sin(np.linspace(0.1, 3.0, len(i))) + 0.004, 0.022 * np.sin(np.linspace(0.1, 3.0, len(i))) * rng.uniform(0.7, 1.4) + 0.002, 2)
                    continue
                nv = max(4, round(np.ptp(line[:, 1]) / 0.024))
                q = turn(dome(plan, line, sign, 4, nv, 0.007, 0.012))
                mat, col = LOOK[what]
                rows = np.arange(nv + 1)
                h = rows / nv
                tone = (0.5 + 0.75 * h**1.3) * np.where(rows % 2, 0.72, 1.12)
                t = np.array(col)[None] * tone[:, None]
                sheet(m, q, mat, np.repeat(np.c_[np.clip(t, 0, 1), np.zeros(nv + 1)][:, None], 5, 1), flip=(sign < 0) != (side < 0))


def bars(m: Fine, c: Car, plan: Plan, upright: Line = (), level: Line = (), mat: str = "chrome", tint: tuple[float, ...] = (0.42, 0.42, 0.42, 0), far: bool = False) -> None:
    """Grille: upright bars (s, from, to, width) and level ones (y, s from, s to, width), standing in their box."""
    for s, y0, y1, w in upright:
        for k in sorted({s, -s}):
            p = plan.nose.at(np.stack([np.full(2 if far else 4, k), np.linspace(y0, y1, 2 if far else 4)], -1)) + (0, 0, 0.010 if far else -0.004)
            a, d = np.array([w / 2, 0, 0]), np.array([0, 0, 0.03])
            sheet(m, np.array([p + a, p - a] if far else [p + a - d, p + a, p - a, p - a - d]), mat, tint, smooth=False)
    for y, s0, s1, w in level:
        k = 4 if far else 9
        p = plan.nose.at(np.stack([np.linspace(s0, s1, k), np.full(k, y)], -1)) + (0, 0, 0.012 if far else -0.002)
        a, d = np.array([0, w / 2, 0]), np.array([0, 0, 0.03])
        sheet(m, np.array([p - a, p + a] if far else [p - a - d, p - a, p + a, p + a - d]), mat, tint, smooth=False)


def bumpers(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """Chrome beams on two struts, with a rubber line along the middle, carried round the corners."""
    lo, hi, kind = c.bumper
    if kind != "chrome":
        return
    mid, h = (lo + hi) / 2, (hi - lo) / 2
    for r, sign in ((plan.nose, 1), (plan.tail, -1)):
        long = c.wide + 0.24
        s = np.concatenate([-np.linspace(long, 0.74, 4 if far else 8), np.linspace(-0.6, 0.6, 2 if far else 4), np.linspace(0.74, long, 4 if far else 8)])
        p = r.at(np.stack([s, np.full(len(s), mid)], -1))
        n = plan.body.normal(p) * (1, 0, 1)
        for _ in range(3):  # Stiffer than the metal it follows.
            p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
            n[1:-1] = 0.25 * n[:-2] + 0.5 * n[1:-1] + 0.25 * n[2:]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        e = np.clip((long - np.abs(s)) / 0.1, 0, 1)[:, None] ** 0.5
        up = np.array([0.0, 1, 0])
        back = 0.055 * (0.35 + 0.65 * e)
        prof = [(-1, -0.03), (-1, 0.045), (-0.86, 0.072), (-0.3, 0.080), (0.3, 0.080), (0.86, 0.070), (1, 0.040), (1, -0.03)]
        rows = np.array([p + up * h * a * (0.55 + 0.45 * e) + n * (back + (d - 0.03) * (0.4 + 0.6 * e)) for a, d in prof])
        tone = np.full(8, 0.42)
        sheet(m, rows, "chrome", np.repeat(np.stack([tone, tone, tone, tone * 0], -1)[:, None], len(s), 1), flip=sign < 0)
        if not far:
            strip = np.array([p + up * v * (0.55 + 0.45 * e) + n * (back + (d - 0.03) * (0.4 + 0.6 * e)) for v, d in ((-0.024, 0.078), (-0.02, 0.092), (0.016, 0.092), (0.02, 0.078))])
            sheet(m, strip, "rubber", BLACK, flip=sign < 0)
            some = np.abs(s) < 0.86
            rng = np.random.default_rng(c.seed + 40 + sign)
            lump = np.clip(0.75 + 0.5 * np.sin(s[some] * 7 + rng.uniform(0, 6)) + 0.3 * np.sin(s[some] * 19), 0.12, 1.3)
            bank(m, (p + up * (h - 0.002) + n * 0.0)[some], n[some], 0.11 * np.clip(lump, 0.6, 1), 0.05 * lump, 4)


def mouldings(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """Strips along the flank between the wheels, and the lips of their arches."""
    b, r = plan.body, c.wheel * c.arch
    if c.moulding:
        y, w, color = c.moulding
        mat, tint = ("chrome", (0.42, 0.42, 0.42, 0)) if color == "chrome" else ("plastic", plain(color))
        gaps = [d for line in c.doors for d in (min(q[0] for q in line), max(q[0] for q in line))]
        ends = [c.half - 0.32, c.axles[0] + r + 0.03, c.axles[0] - r - 0.03, c.axles[1] + r + 0.03, c.axles[1] - r - 0.03, -c.half + 0.30]
        for z1, z0 in zip(ends[::2], ends[1::2], strict=True):
            if z1 - z0 < 0.1:
                continue
            cuts = [z1, *sorted((g for g in set(gaps) if z0 + 0.05 < g < z1 - 0.05), reverse=True), z0]
            for a, d in itertools.pairwise(cuts):
                a, d = a - 0.006, d + 0.006
                z = np.r_[a, np.linspace(a - 0.012, d + 0.012, 2 if far else 4), d]
                p = b.flank(np.stack([z, np.full(len(z), y)], -1))
                n = b.normal(p)
                k = np.r_[0.35, np.ones(len(z) - 2), 0.35][:, None]
                up = np.array([0, 1.0, 0])
                rows = np.array([p + up * v * w / 2 * (0.6 + 0.4 * k) + n * q * k for v, q in ((-1, -0.004), (-0.8, 0.010), (0.8, 0.010), (1, -0.004))])
                for s in (1, -1):
                    sheet(m, rows * (s, 1, 1), mat, tint, flip=s < 0)
    for az in c.axles:
        t = np.linspace(-0.16, np.pi + 0.16, 9 if far else 24)
        y = c.wheel + r * np.sin(np.clip(t, 0, np.pi)) - np.where((t < 0) | (t > np.pi), 0.075, 0)
        z = az - r * np.cos(np.clip(t, 0, np.pi))
        p = b.flank(np.stack([bent(c, np.full(len(z), c.wide), z), np.maximum(y, c.low[0][1] + 0.02)], -1))
        n = b.normal(p)
        for s in (1, -1):
            pp, nn = (p, n) if s > 0 else ((p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1])
            if c.chrome_edge:
                ribbon(m, pp, nn, [(0.022, -0.003), (0.012, 0.010), (-0.006, 0.0), (-0.004, -0.04)], "chrome", (0.36, 0.36, 0.36, 0), closed=False)
            else:
                low = c.skirt is not None
                col = np.array(plain(c.skirt[1] if low else c.color, "car")) * (0.75, 0.75, 0.75, 1)
                ribbon(m, pp, nn, [(0.024, -0.003), (0.008, 0.006), (-0.005, -0.002), (-0.003, -0.04)], "car", col, closed=False)


def wells(m: Fine, c: Car, plan: Plan, far: bool, rng: np.random.Generator) -> None:
    """The dark inside of each arch, slush frozen up into it, and the snow the tyre stands in."""
    b, r = plan.body, c.wheel * c.arch - 0.004
    for az in c.axles:
        t = np.linspace(-0.2, np.pi + 0.2, 7 if far else 11)
        z, y = az - r * np.cos(np.clip(t, 0, np.pi)), c.wheel + r * np.sin(np.clip(t, 0, np.pi)) - np.where((t < 0) | (t > np.pi), 0.11, 0)
        y = np.maximum(y, c.low[0][1] + 0.03)
        x = b.flank(np.stack([bent(c, np.full(len(z), c.wide), z), y], -1))[:, 0] - 0.012
        rows = np.array([np.stack([np.full(len(z), v) if v < 0.7 else x, y, z], -1) for v in (0.9, 0.52)])
        wall = np.array([rows[1], np.stack([np.full(len(z), 0.52), np.full(len(z), y.min()), np.linspace(z[0], z[-1], len(z))], -1)])
        for s in (1, -1):
            for p in (rows, wall):
                sheet(m, p * (s, 1, 1), "rubber", (0.32, 0.32, 0.32, 0), flip=s < 0)
            if not far:
                q = np.linspace(np.radians(8), np.radians(172), 11)
                thick = (0.02 + 0.022 * rng.uniform(0, 1, 11) + 0.03 * np.exp(-(((q - np.radians(24)) / 0.5) ** 2))) * np.clip(1.15 + 1.3 * np.sin(q * 3.1 + rng.uniform(0, 6)), 0.12, 1.25)
                lump = []
                for u, deep in ((0.0, 0.0), (0.45, 1.0), (0.85, 0.9), (1.0, 0.1)):
                    v = r - thick * deep
                    lump.append(np.stack([(c.wide - 0.27 + 0.19 * u) - 0.012 * rng.uniform(0, 1, 11) * (u > 0.8), c.wheel + v * np.sin(q), az - v * np.cos(q)], -1))
                sheet(m, np.array(lump) * (s, 1, 1), "snow", (0.3, 0.29, 0.5, 0), flip=s > 0)
            # Pushed up round the tyre, highest in front and behind.
            n, rings = (8, (0.0, 1.0)) if far else (15, (0.0, 0.45, 1.0))
            a = np.arange(n) / n * 2 * np.pi
            wob = 1 + 0.16 * np.sin(2 * a + rng.uniform(0, 6)) + 0.1 * np.sin(5 * a + rng.uniform(0, 6))
            ring = []
            for u in rings:
                rz, rx = 0.15 + 0.27 * u * wob, 0.085 + 0.17 * u * wob
                up = 0.062 + 0.05 * np.sin(a) ** 2
                ring.append(np.stack([s * (c.wide - 0.125) + rx * np.cos(a), up * (1 - u) ** 1.3 - 0.05 * u + 0.012 * np.sin(4 * a + u * 5) * (u * (1 - u) * 4), az - rz * np.sin(a)], -1))
            sheet(m, np.array(ring)[::-1], "snow", (0.41, 0.41, 0.5, 0.0), loop=True)


def wheel(m: Fine, c: Car, x: float, z: float, far: bool, rng: np.random.Generator) -> None:
    """Tyre with its tread, rim and cover, turned round x. It stands on the bare origin: the page heaps its own snow against it."""
    r, w = c.wheel, 0.19
    side = 1 if x > 0 else -1
    # Turned so that its own z points outward along the axle.
    m.push((x, -z, r - 0.012), roll=90 * side)
    m.push(yaw=float(rng.uniform(0, 60)))
    n = 12 if far else 18
    black, rim, dark = plain("#1c1c1e", "rubber"), (0.27, 0.27, 0.28, 0.0), plain("#141416", "rubber")
    wall = (0.8, 0.8, 0.8, 0.0)  # Sidewalls are grey with salt.
    a = np.arange(n)[::-1] * 2 * np.pi / n  # The side turned to the car.
    m.add(np.stack([r * 0.985 * np.cos(a), r * 0.985 * np.sin(a), np.full(n, -w * (0.4 if far else 0.5))], -1), [range(n)], "rubber", (0.3, 0.3, 0.3, 0))
    if far:
        if c.hub != "wire":
            k, half = (5, 0.36) if c.hub == "cast" else (9, 0.07)
            for i in range(k):
                t = (i + 0.5) * 2 * np.pi / k
                q = [(r * q_ * np.cos(t + d), r * q_ * np.sin(t + d), w * h) for q_, d, h in ((0.30, -half * 0.5, 0.445), (0.56, -half, 0.435), (0.56, half, 0.435), (0.30, half * 0.5, 0.445))]
                m.add(np.array(q), [(0, 1, 2, 3)], "rubber", dark)
        m.lathe([(r, -w * 0.4), (r, w * 0.3), (r * 0.95, w * 0.48), (r * 0.66, w * 0.47)], "rubber", n, tint=wall)
        m.lathe([(r * 0.66, w * 0.44), (r * 0.60, w * 0.46), (r * 0.56, w * 0.40), (0.0, w * 0.42)], "chrome" if c.hub == "wire" else "metal", n, tint=(0.2, 0.2, 0.2, 0) if c.hub != "wire" else (0.25, 0.25, 0.25, 0))
        m.pop()
        m.pop()
        return
    # Tread: two grooves with snow trodden into them.
    ribs = [(-0.42, -0.17), (-0.11, 0.12), (0.18, 0.40)]
    line: list[tuple[float, float]] = [(r * 0.97, -w / 2)]
    for a, b in ribs:
        line += [(r * 0.978, a * w - 0.0005), (r, a * w), (r, b * w), (r * 0.978, b * w + 0.0005)]
    m.lathe(line, "rubber", n, tint=(0.55, 0.55, 0.55, 0))
    for a, b in itertools.pairwise(ribs):
        m.lathe([(r * 0.989, a[1] * w), (r * 0.991, b[0] * w)], "snow", n, tint=(0.42, 0.42, 0.40, 0))
    m.lathe([(r * 0.978, w * 0.402), (r * 0.962, w * 0.475), (r * 0.88, w * 0.53), (r * 0.76, w * 0.525), (r * 0.655, w * 0.45)], "rubber", n, tint=wall)
    # Lugs over the shoulder, and a raised ring on the wall.
    for i in range(22):
        a, d = i * 2 * np.pi / 22, 0.055
        p = lambda q, t, h: (q * np.cos(t), q * np.sin(t), h)
        v = [p(r * 1.004, a - d, w * 0.29), p(r * 1.004, a + d, w * 0.29), p(r * 0.984, a + d, w * 0.445), p(r * 0.984, a - d, w * 0.445), p(r * 0.945, a + d * 0.8, w * 0.50), p(r * 0.945, a - d * 0.8, w * 0.50)]
        m.add(np.array(v), [(0, 1, 2, 3), (3, 2, 4, 5)], "rubber", (0.62, 0.62, 0.62, 0))
    m.lathe([(r * 0.865, w * 0.528), (r * 0.852, w * 0.543), (r * 0.84, w * 0.53)], "rubber", n, tint=(0.95, 0.95, 0.95, 0))
    if c.hub == "wire":
        m.lathe([(r * 0.785, w * 0.529), (r * 0.77, w * 0.537), (r * 0.75, w * 0.523)], "plastic", n, tint=plain("#a3a094"))
    # The rim's edge, turned in to where it holds the tyre.
    edge = [(r * 0.665, w * 0.455), (r * 0.655, w * 0.51), (r * 0.625, w * 0.49)]
    if c.hub == "disc":
        m.lathe([*edge, (r * 0.60, w * 0.44), (r * 0.56, w * 0.435), (r * 0.42, w * 0.50), (r * 0.26, w * 0.475), (r * 0.21, w * 0.53), (0, w * 0.54)], "metal", n, tint=rim)
        for i in range(14):
            a = i * np.pi / 7
            p = lambda q, t, h: (q * np.cos(t), q * np.sin(t), h)
            v = [p(r * 0.44, a - 0.05, w * 0.4985), p(r * 0.445, a + 0.05, w * 0.4985), p(r * 0.565, a + 0.07, w * 0.446), p(r * 0.565, a - 0.07, w * 0.446)]
            m.add(np.array(v), [(3, 2, 1, 0)], "rubber", dark)
    elif c.hub == "wire":
        m.lathe([*edge, (r * 0.58, w * 0.40), (r * 0.52, w * 0.26), (r * 0.22, w * 0.30)], "chrome", n, tint=(0.14, 0.14, 0.15, 0))
        m.lathe([(r * 0.24, w * 0.30), (r * 0.22, w * 0.49), (r * 0.17, w * 0.55), (0, w * 0.57)], "chrome", 14, tint=(0.34, 0.34, 0.34, 0))
        for i in range(20):
            t = i * np.pi / 10
            d = 0.16 if i % 2 else -0.16
            m.tube([(r * 0.21 * np.cos(t), r * 0.21 * np.sin(t), w * (0.47 if i % 2 else 0.40)), (r * 0.60 * np.cos(t + d), r * 0.60 * np.sin(t + d), w * 0.45)], 0.0032, "chrome", 3, (0.5, 0.5, 0.5, 0), caps=False)
    else:  # cast, five spokes that widen to the rim
        m.lathe([*edge, (r * 0.60, w * 0.40), (r * 0.57, w * 0.10), (0, w * 0.06)], "metal", n, tint=(0.10, 0.10, 0.10, 0))
        m.lathe([(r * 0.28, w * 0.1), (r * 0.27, w * 0.05)], "rubber", 8, tint=dark)
        alloy = (0.40, 0.40, 0.41, 0)
        for i in range(5):
            a = i * 2 * np.pi / 5
            u, s_ = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
            rows = []
            for q, half, top in ((0.13, 0.055, 0.44), (0.24, 0.036, 0.46), (0.40, 0.036, 0.465), (0.54, 0.048, 0.455), (0.615, 0.075, 0.44)):
                o = u * r * q
                rows.append([o + s_ * half * k + np.array([0, 0, w * h]) for k, h in ((-1.0, top - 0.24), (-0.82, top - 0.03), (0, top), (0.82, top - 0.03), (1.0, top - 0.24))])
            v = np.array(rows)
            f = [(j * 5 + k, (j + 1) * 5 + k, (j + 1) * 5 + k + 1, j * 5 + k + 1) for j in range(4) for k in range(4)]
            m.add(v.reshape(-1, 3), f, "metal", alloy, smooth=True)
            o = u * r * 0.17 + s_ * 0.0
            m.lathe([(0.011, w * 0.44), (0.010, w * 0.485), (0, w * 0.49)], "chrome", 6, at=(float(o[0]) + float(s_[0]) * 0.03, float(o[1]) + float(s_[1]) * 0.03, 0), tint=(0.3, 0.3, 0.3, 0))
        m.lathe([(r * 0.115, w * 0.44), (r * 0.105, w * 0.50), (r * 0.09, w * 0.512), (0, w * 0.516)], "metal", 14, tint=(0.33, 0.33, 0.34, 0))
    m.tube([(r * 0.60 * np.cos(0.4), r * 0.60 * np.sin(0.4), w * 0.46), (r * 0.57 * np.cos(0.4), r * 0.57 * np.sin(0.4), w * 0.56)], 0.004, "rubber", 5, black)
    m.pop()
    # Snow lies in the lower rim, and a dusting on the wall over it.
    t0 = -side * np.pi / 2

    def crescent(u: Array, v: Array) -> Array:
        t = t0 + (u - 0.5) * 2.0
        deep = 0.20 * r * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) * (1 + 0.25 * np.sin(9 * u + side)) + 0.002
        q = r * 0.65 - v * deep
        return np.stack([q * np.cos(t), q * np.sin(t), w * (0.545 - 0.19 * v**1.6)], -1)
    # The wheel's own x points down or up, whichever side it is on.
    m.grid(lambda u, v: crescent(u, v)[:, [1, 0, 2]] * (-1, 1, 1), 10, 3, "snow")
    m.pop()


# --- What stands out from the body
def mirrors(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """A foot on the door, an arm, a shell with the glass set back in it, and snow on top."""
    z, y, shell = c.mirror
    b = plan.body
    p0 = b.flank(np.array([[z, y]]))[0]
    chrome = shell == "chrome"
    mat, tint = ("chrome", (0.4, 0.4, 0.4, 0)) if chrome else ("car", plain(c.color, "car")) if shell == "body" else ("plastic", plain(shell))
    wide, tall = (0.088, 0.062) if not c.bed else (0.095, 0.088)
    at = p0 + (0.125 if not c.bed else 0.155, 0.038 if not c.bed else 0.05, -0.02)
    q = lambda v, e: np.sign(v) * np.abs(v) ** e
    k = 7 if far else 14
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    for s in (1, -1):
        turn = lambda v, s=s: np.asarray(v) * (s, 1, 1)
        # The arm: broad where it stands on the door, on under the shell.
        n = b.normal(p0[None])[0]
        axis = [p0 - n * 0.02, p0 + n * 0.012, p0 + (0.045, 0.012, -0.004), at + (-0.045, -0.012, 0.0)]
        rows = []
        for o, ry, rz in zip(axis, (0.040, 0.037, 0.021, 0.026), (0.062, 0.058, 0.033, 0.03)):
            e = np.linspace(0, 2 * np.pi, 5 if far else 10, endpoint=False)
            rows.append(np.stack([np.full(len(e), o[0]), o[1] + ry * q(np.sin(e), 0.8), o[2] - rz * q(np.cos(e), 0.8)], -1))
        sheet(m, turn(rows), "plastic" if not chrome else mat, plain("#1a1a1c") if not chrome else tint, loop=True, flip=s < 0)
        # The shell, drawn out toward the nose.
        rows = []
        steps = ((0.088, 0.002), (0.078, 0.55), (0.055, 0.80), (0.015, 0.96), (-0.03, 1.0), (-0.045, 0.99), (-0.050, 0.94), (-0.042, 0.88))
        for dz, r in steps[1::2] if far else steps:
            rows.append(np.stack([at[0] - 0.012 * (1 - r) + wide * r * q(np.cos(a), 0.55), at[1] + tall * r * q(np.sin(a), 0.6), np.full(k, at[2] + dz) - 0.10 * (at[0] + wide * r * q(np.cos(a), 0.55) - p0[0]) + 0.012], -1))
        rows = np.array(rows)
        sheet(m, turn(rows), mat, tint, loop=True, flip=s > 0)
        glass = rows[-1]
        put(m, turn(np.vstack([glass.mean(0)[None], glass])), [((0, i + 1, (i + 1) % k + 1) if s < 0 else (0, (i + 1) % k + 1, i + 1)) for i in range(k)], "car", np.vstack([(0.10, 0.12, 0.18, 0), np.where((glass[:, 1] < at[1])[:, None], (0.42, 0.42, 0.44, 0), (0.05, 0.07, 0.12, 0))]), smooth=False)
        snow_top = turn(at) + (0, tall * 0.86, 0.018)
        heap(m, snow_top, wide * 0.99, 0.058, 0.046 + 0.010 * s, c.seed + 60 + s, 8 if far else 14, 2 if far else 4, 0.08)


def wipers(m: Fine, c: Car, plan: Plan) -> None:
    """Two arms from the well under the glass, blades lying on it, or stood up off it for the night."""
    foot = plan.fore[:, 1].min()
    metal, black = ("rubber", (0.55, 0.55, 0.55, 0)), ("rubber", (0.3, 0.3, 0.3, 0))
    b = plan.body
    for x, long in ((0.50, 0.52), (-0.10, 0.52)):
        on = lambda px, py: b.end(np.array([[px, py]]), 1)[0]
        pivot = on(x, foot - 0.008) + (0, 0.012, 0.01)
        rod(m, [pivot - (0, 0.03, 0), pivot + (0, 0.014, 0.0)], [0.016, 0.012], metal[0], 7, metal[1])
        if c.lifted:
            n = b.normal(on(x, foot + 0.1)[None])[0]
            tip = pivot + (-0.10, 0.10, 0) + n * 0.44
            rod(m, [pivot, pivot + n * 0.05 + (-0.01, 0.02, 0), tip], [0.008, 0.006, 0.004], metal[0], 5, metal[1])
            d = np.array([-0.18, 0.55, -0.42]) * 0.36
            rod(m, [tip - d * 1.1, tip + n * 0.012, tip + d * 1.1], 0.0045, black[0], 5, black[1])
            q = np.array([tip - d * 0.95, tip, tip + d * 0.95])
            bank(m, q + (0, 0.003, 0), np.tile((0.0, 0, 1), (3, 1)), 0.009, 0.012, 2)
            continue
        p = []
        for u in np.linspace(0.02, 1, 7):
            g = on(x - u * long, foot + 0.022 + 0.055 * u)
            p.append(g + b.normal(g[None])[0] * 0.010)
        p = np.array(p)
        rod(m, [pivot, (pivot + p[3]) / 2 + (0, 0.02, 0.022), p[3] + (0, 0.010, 0.010)], [0.009, 0.007, 0.005], metal[0], 5, metal[1])
        rod(m, p, 0.0055, black[0], 5, black[1])
        rod(m, [p[1] + (0, 0.008, 0.007), p[3] + (0, 0.014, 0.012), p[5] + (0, 0.008, 0.007)], 0.0035, metal[0], 4, metal[1])


def handles(m: Fine, c: Car, plan: Plan) -> None:
    places, mat = c.handles
    b = plan.body
    for z, y in places:
        p = b.flank(np.array([[z + 0.075, y], [z, y], [z - 0.075, y], [z - 0.115, y - 0.004]]))
        n = b.normal(p)
        for s in (1, -1):
            t = lambda v, s=s: np.asarray(v) * (s, 1, 1)
            if mat == "chrome":
                # A bar on two feet over a pressed hollow, a button at its end.
                rod(m, t([p[0] - n[0] * 0.01, p[0] + n[0] * 0.022, p[1] + n[1] * 0.027, p[2] + n[2] * 0.022, p[2] - n[2] * 0.01]), [0.011, 0.0095, 0.009, 0.0095, 0.011], "chrome", 7, (0.42, 0.42, 0.42, 0))
                rod(m, t([p[3] - n[3] * 0.004, p[3] + n[3] * 0.012]), 0.013, "chrome", 9, (0.34, 0.34, 0.34, 0))
            else:
                # A flap over a dark hollow.
                q = b.flank(curved([(z + 0.10, y - 0.026, 0.02), (z + 0.10, y + 0.026, 0.02), (z - 0.10, y + 0.026, 0.02), (z - 0.10, y - 0.026, 0.02)], 0.1, 4))
                q, nn = round_the(b, q)
                q, nn = (q, nn) if s > 0 else ((q * (-1, 1, 1))[::-1], (nn * (-1, 1, 1))[::-1])
                ribbon(m, q, nn, [(0.004, -0.002), (0.0, 0.004), (-0.004, 0.003)], "rubber", BLACK)
                mid = q.mean(0) + nn.mean(0) * 0.003
                put(m, np.vstack([mid[None], q + nn * 0.003]), [(0, i + 1, (i + 1) % len(q) + 1) for i in range(len(q))], "rubber", (0.35, 0.35, 0.35, 0))
                e = np.array([p[0] + (0, 0.010, 0.012), p[1] + (0, 0.010, 0), p[2] + (0, 0.010, -0.012)])
                up = np.array([0, 1.0, 0])
                rows = np.array([e + up * v + n[:3] * d for v, d in ((-0.018, 0.012), (-0.016, 0.019), (0.012, 0.019), (0.016, 0.004))])
                sheet(m, t(rows), "car", plain(c.color, "car"), flip=s < 0)
                rod(m, t([p[3] + (0, -0.012, 0.012), p[3] + (0, -0.012, 0.012) + n[3] * 0.006]), 0.009, "chrome", 9, (0.3, 0.3, 0.3, 0))
            lump = b.flank(np.stack([np.linspace(z + 0.07, z - 0.07, 6), np.full(6, y + (0.007 if mat == "chrome" else 0.024))], -1))
            w = np.sin(np.linspace(0.15, 3.0, 6))
            bank(m, t(lump + n[0] * 0.004), np.tile(t(n[0] * (1, 0, 1)), (6, 1)), 0.026 * w + 0.003, 0.018 * w + 0.002, 3)


def plate(m: Fine, c: Car, plan: Plan) -> None:
    """A licence plate behind, blank under its film of salt, in a dark frame with two bolts and a lamp over it."""
    y = c.plate
    z = -min(plan.body.end(np.array([[x, v] for x in (0, 0.14, -0.14) for v in (y - 0.07, y + 0.07)]), -1)[:, 2])
    m.bevel_box((-0.165, z - 0.008, y - 0.085), (0.165, z + 0.012, y + 0.085), 0.006, "rubber", (0.5, 0.5, 0.5, 0))
    flat = lambda a, b, d, col: m.box((a[0], z + 0.008, y + a[1]), (b[0], z + d, y + b[1]), "paint", plain(col, "paint"), skip="f")
    flat((-0.15, -0.072), (0.15, 0.072), 0.0135, "#a9aba6")
    flat((-0.15, 0.035), (0.15, 0.072), 0.0142, "#4a5f80")
    for i, x in enumerate((-0.115, -0.078, -0.041, 0.02, 0.057, 0.094)):
        flat((x, -0.045), (x + (0.024 if i % 4 else 0.012), 0.018), 0.0142, "#525a68")
    for x in (-0.09, 0.09):
        m.tube([(x, z + 0.012, y + 0.056), (x, z + 0.018, y + 0.056)], 0.007, "chrome", 6)
    m.bevel_box((-0.05, z - 0.004, y + 0.098), (0.05, z + 0.022, y + 0.115), 0.004, "rubber", BLACK)
    bank(m, np.array([[x, y + 0.084, -z - 0.010] for x in np.linspace(-0.155, 0.155, 8)]), np.tile((0.0, 0, -1), (8, 1)), 0.016, 0.02 + 0.014 * np.sin(np.linspace(0, 7, 8)), 3)


def aerial(m: Fine, x: float, z: float, y: float, long: float = 0.75, far: bool = False) -> None:
    if far:
        rod(m, [(x, y, z), (x * 1.03, y + long, z - 0.09)], 0.003, "chrome", 3, caps=False)
        return
    rod(m, [(x, y - 0.02, z), (x, y + 0.03, z)], [0.016, 0.010], "chrome", 8)
    rod(m, [(x, y, z), (x * 1.01, y + long * 0.5, z - 0.03), (x * 1.03, y + long, z - 0.09)], [0.0035, 0.0025, 0.0018], "chrome", 4)
    pillow(m, (x * 1.03, y + long, z - 0.09), (0.006, 0.006, 0.006), "chrome", CHROME, 1.0, nu=6, nv=4)


def exhaust(m: Fine, c: Car, x: float, y: float = 0.25) -> None:
    z = -c.half + c.bow[1] * (abs(x) / c.wide) ** 2.4 + 0.03
    rod(m, [(x, y, z + 0.9), (x, y, z + 0.25), (x + 0.01, y - 0.015, z - 0.035)], 0.024, "metal", 9, (0.16, 0.14, 0.12, 0), caps=False)
    rod(m, [(x + 0.01, y - 0.015, z - 0.035), (x, y, z + 0.1)], 0.021, "rubber", 9, (0.1, 0.1, 0.1, 0), caps=False)
    pillow(m, (x - 0.02, y + 0.03, z + 0.75), (0.13, 0.07, 0.28), "metal", (0.12, 0.11, 0.10, 0), 0.6, nu=10, nv=4)


def hints(m: Fine, c: Car, plan: Plan) -> None:
    """The far version's gaps, handles, plate and lamps, as flat strips a finger's breadth off the metal: through the zoom they are still seen."""
    b = plan.body
    for line in c.doors:
        p, n = round_the(b, b.flank(curved(line, 0.55, 2)))
        for s in (1, -1):
            q, k = (p, n) if s > 0 else ((p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1])
            ribbon(m, q, k, [(0.005, 0.014), (-0.005, 0.014)], "rubber", BLACK)
    places, mat = c.handles
    for z, y in places:
        p = b.flank(np.array([[z + 0.085, y], [z - 0.085, y]]))
        up, out = np.array([0, 0.013, 0]), np.array([0.02, 0, 0])
        for s in (1, -1):
            sheet(m, np.array([p - up + out, p + up + out * 0.6]) * (s, 1, 1), *(("chrome", (0.42, 0.42, 0.42, 0)) if mat == "chrome" else ("rubber", BLACK)), flip=s < 0)
    z = -min(b.end(np.array([[x, c.plate + v] for x in (0, 0.14) for v in (-0.07, 0.07)]), -1)[:, 2])
    for lo, hi, d, col in ((-0.08, 0.08, 0.012, "#8f918d"), (0.035, 0.08, 0.016, "#4a5f80")):
        m.box((-0.16, z, c.plate + lo), (0.16, z + d, c.plate + hi), "paint", plain(col, "paint"), skip="flrtb")
    for corners, what in c.lamps:
        if what != "head":
            continue
        p, n = round_the(b, plan.nose.at(curved(corners, 0.4, 1)))
        for s in (1, -1):
            q, k = (p, n) if s > 0 else ((p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1])
            ribbon(m, q, k, [(0.008, 0.007), (-0.007, 0.007)], "rubber", BLACK)


# --- Glass
def fans(c: Car, plan: Plan) -> Callable[[Array], Array]:
    """Where the two wipers have been, (x, y): at rest they point to the passenger's side, and sweep up from there to a little past upright."""
    foot, top = plan.fore[:, 1].min() - 0.02, plan.fore[:, 1].max()
    mid = plan.body.end(np.array([[0.0, foot + 0.03], [0.0, top]]), 1)
    slope = float(np.hypot(1, (mid[0, 2] - mid[1, 2]) / (top - foot - 0.03)))
    long = min(0.70, 0.88 * slope * (top - foot))
    a, b = np.radians((7, 112))

    def fn(q: Array) -> Array:
        out = []
        for x in (0.50, -0.10):
            u, v = x - q[:, 0], (q[:, 1] - foot) * slope
            r = np.hypot(u, v)
            out.append(np.max([r - long, 0.1 - r, u * np.sin(a) - v * np.cos(a), v * np.cos(b) - u * np.sin(b)], 0))
        return np.min(out, 0)
    return fn


def creep(q: Array, seed: float) -> Array:
    """The way frost grows: uneven at three sizes, about -1 to 1."""
    a, b = q[..., 0] + seed * 1.7, q[..., 1] + seed * 0.9
    return 0.5 * np.sin(a * 7.1 + 2.1 * np.sin(b * 9.3)) * np.cos(b * 11.7 + a * 2.2) + 0.3 * np.sin(a * 23.7 + b * 17.0) + 0.3 * np.sin(a * 41 - b * 33 + seed)


def rime(m: Fine, c: Car, plan: Plan, far: bool, covered: Callable[[Array], Array]) -> None:
    """Frost from the edges of every pane inward, thickest in the lower corners; round the wipers' fans; and whole under snow, so that from within one sees white and not the sky."""
    b = plan.body
    clear = fans(c, plan)

    def upright(line: Array, on: Callable[[Array], Array], seed: float) -> None:
        lo, tall, back, front = line[:, 1].min(), np.ptp(line[:, 1]), line[:, 0].min(), line[:, 0].max()

        def reach(p: Array) -> Array:
            h = (p[:, 1] - lo) / tall
            corner = np.exp(-(((p[:, 0] - back) / 0.16) ** 2 + (h * tall / 0.17) ** 2)) + 0.8 * np.exp(-(((p[:, 0] - front) / 0.13) ** 2 + (h * tall / 0.15) ** 2))
            return c.frost * (0.014 + 0.05 * (1 - h) ** 2 + 0.13 * corner) * (1 + 0.55 * creep(p, seed))
        rim(m, line, on, reach, 0.16 if far else 0.048, far, seed)
    for i, line in enumerate(plan.side):
        for s in (1, -1):
            upright(line, lambda q, s=s: b.flank(q, 0.016) * (s, 1, 1), c.seed + i * 2.3 + (s > 0) * 5.1)
    for line, sign in ((plan.fore, 1), (plan.aft, -1)):
        if b.normal(b.end(line.mean(0)[None], sign))[0, 1] < 0.42:
            upright(line, lambda q, sign=sign: b.end(q, sign, 0.016), c.seed + 31.0)
            continue
        q = fill(line, 8 if far else 20, 4 if far else 12)
        d = -within(line)(q.reshape(-1, 2)).reshape(q.shape[:2])
        h = (q[..., 1] - line[:, 1].min()) / np.ptp(line[:, 1])
        much = 0.95 * (1 - ease(-0.004, 1.0, d / np.maximum(c.frost * (0.03 + 0.06 * (1 - h) ** 2) * (1 + 0.7 * creep(q, c.seed + 11 * sign)), 0.01)))
        if sign > 0 and c.wiped:
            f = clear(q.reshape(-1, 2)).reshape(h.shape)
            much = np.maximum(much, ease(-0.004, 0.035, f + 0.012 * creep(q, 3)) * (0.46 + 0.22 * creep(q, 8)))
            much = np.where(f < -0.01, 0.0, much)
            # Whoever drove it scratched the rest off in strokes.
            much = much * np.where(h > 0.55, 0.72, 1.0)
        if sign < 0 and c.swept:
            # A sleeve went over it in three arcs and left their edges.
            a = np.hypot(q[..., 0] + 0.35, (q[..., 1] - line[:, 1].min() + 0.22) * 1.6)
            streak = 0.5 + 0.5 * np.sin(a * 46 + 0.8 * creep(q, 2))
            inner = ease(0.03, 0.10, d) * (np.abs(q[..., 0]) < c.swept)
            much = np.where(inner > 0.3, np.maximum(0.0, 0.26 * streak**3), np.maximum(much, 0.75 + 0.2 * creep(q, 5)))
        much = np.where(covered(b.end(q, sign).reshape(-1, 3)).reshape(h.shape), 1.0, much)
        if far:
            much = np.where(much > 0.45, 1.0, 0.0)
        frost(m, b.end(q, sign, 0.016), much, both=True)


def glazing(c: Car, plan: Plan) -> Fine:
    """The glass itself, for the page's `pane`. The packer tells panes apart by which corners hang together and measures each across its normal: so every pane is one piece, with one normal."""
    g = Fine()
    b = plan.body

    def pane(p: Array, away: Array) -> None:
        r, k = p.shape[:2]
        n = np.cross(p[0, -1] - p[0, 0], p[-1, 0] - p[0, 0])
        n = n / np.linalg.norm(n)
        turn = n @ away < 0
        j, i = np.meshgrid(np.arange(r - 1), np.arange(k - 1), indexing="ij")
        f = np.stack([j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i], -1).reshape(-1, 4)
        across, up = np.linalg.norm(np.diff(p, axis=1), axis=-1), np.linalg.norm(np.diff(p, axis=0), axis=-1)
        uv = np.stack([np.pad(np.cumsum(across, 1), ((0, 0), (1, 0))), np.pad(np.cumsum(up, 0), ((1, 0), (0, 0)))], -1)
        old = len(g.faces)
        g.add(blender(p.reshape(-1, 3)), (f[:, ::-1] if turn else f).tolist(), "glass_dark", uv=uv.reshape(-1, 2), smooth=True)
        for q in range(old, len(g.faces)):
            g.normals[q] = np.tile(blender(-n if turn else n), (4, 1))
    for line in plan.side:
        q = b.flank(fill(line, 6, 4), 0.0145)
        for s in (1, -1):
            pane(q * (s, 1, 1), np.array([s, 0.0, 0]))
    for line, sign in ((plan.fore, 1), (plan.aft, -1)):
        pane(b.end(fill(line, 10, 5), sign, 0.0145), np.array([0.0, 0.3, sign]))
    for corners, what in c.lamps:
        if what == "head":
            q = dome(plan, curved(corners, 0.1, 4), 1, 5, 3, 0.002, 0.006)
            for s in (1, -1):
                pane(q * (s, 1, 1), np.array([0.0, 0, 1]))
    return g


# --- Snow
def ledges(m: Fine, c: Car, plan: Plan, rng: np.random.Generator) -> None:
    """What slid down each side window and stayed along its foot, most of it in one corner."""
    b = plan.body
    for line in plan.side:
        lo, back, front = line[:, 1].min(), line[:, 0].min(), line[:, 0].max()
        # Along its foot, as far as that is level.
        z = np.linspace(back + 0.03, front - 0.03, 13)
        for s in (1, -1):
            t = np.linspace(0, 1, 13)
            t = t if rng.uniform() < 0.7 else 1 - t
            lump = np.exp(-3.2 * t) + 0.18 + 0.12 * np.sin(z * 17 + rng.uniform(0, 6))
            lump = np.clip(lump, 0.05, 1.1) * np.minimum(1, np.minimum(np.arange(13), np.arange(13)[::-1]) / 2 + 0.1)
            p = b.flank(np.stack([z, np.full(13, lo + 0.006)], -1), 0.012) * (s, 1, 1)
            bank(m, p, np.tile((s, 0.0, 0), (13, 1)), 0.012 + 0.022 * lump, rng.uniform(0.05, 0.10) * lump + 0.004, 3)


def snow(c: Car, plan: Plan) -> tuple[Field, Callable[[Array], Array]]:
    """The load on it, and whether a place on glass lies under it."""
    b = plan.body
    screen, rear = plan.fore, plan.aft
    top_f, foot_f, top_r, foot_r = screen[:, 1].max(), screen[:, 1].min(), rear[:, 1].max(), rear[:, 1].min()
    ph = np.random.default_rng(c.seed).uniform(0, 6.28, 9)
    clear = fans(c, plan)
    roof_front, roof_back = b.end(np.array([[0, top_f]]), 1)[0, 2], b.end(np.array([[0, top_r]]), -1)[0, 2]
    foot_front, foot_back = b.end(np.array([[0, foot_f]]), 1)[0, 2], b.end(np.array([[0, foot_r]]), -1)[0, 2]
    line_ = lambda x: c.slid * (1 + 0.16 * np.sin(x * 2.6 + ph[0]) + 0.07 * np.sin(x * 7.1 + ph[1]) + 0.04 * np.sin(x * 17 + ph[4])) + 0.1 * x * np.sin(ph[2])
    own_f, own_r = within(screen), within(rear)

    def much(x: Array, y: Array, z: Array) -> Array:
        """How much of a full load lies at a place on the metal."""
        zz = bent(c, x, z)
        out = np.full(x.shape, 0.9)
        t = (roof_front - zz) / (roof_front - foot_front)
        fore = (t > 0.0) & (t < 1.0) & (y > foot_f - 0.02)
        q = np.stack([x.ravel(), y.ravel()], -1)
        if c.wiped:
            f = clear(q).reshape(x.shape)
            glassy = np.where((f < 0.016) | (t < 0.84 + 0.05 * np.sin(x * 9 + ph[5])), 0.0, 0.55)
        else:
            glassy = np.where(t < line_(x), 0.0, 0.42 + 0.6 * np.clip((t - line_(x)) / 0.45, 0, 1))
        # A post is too steep and narrow to hold any.
        glassy = np.where(own_f(q).reshape(x.shape) > 0.035, np.where(c.wiped, 0.0, glassy * 0.8), glassy)
        lee = 0.35 * np.exp(-(((t - 1.06) / 0.2) ** 2)) * (z > c.middle) * (0.3 if c.wiped else 1)
        u = (zz - roof_back) / (foot_back - roof_back + 1e-6)
        aft = (u > 0.0) & (u < 1.0) & (y > foot_r - 0.02) & (abs(foot_back - roof_back) > 0.15)
        glass_r = own_r(q).reshape(x.shape) < 0.05
        held = 0.55 + 0.5 * np.clip(u, 0, 1) if not c.swept else np.where(glass_r & (np.abs(x) < c.swept + 0.06), np.where(u > 0.86 + 0.05 * np.sin(x * 11), 0.8, 0.0), 0.6)
        out = np.where(fore, glassy, np.where(aft, held, out + lee))
        for bx, bz, wx, wz in c.brushed:
            e = np.hypot((x - bx) / wx, (z - bz) / wz) + 0.10 * np.sin(np.arctan2(z - bz, x - bx) * 5 + ph[6])
            streak = 0.10 + 0.10 * np.sin((x * 0.6 + z) * 70 + 3 * np.sin(x * 9))
            out = out * (streak + (1 - streak) * ease(0.86, 1.12, e))
        return np.clip(out, 0, 1.25)

    lowest = 0.62 if not c.bed else 0.66
    white = load(plan.body.f, c.snow, lambda x, z, y: much(x, y, z), seed=c.seed, floor=lowest)
    return white, lambda p: white.at(p + b.normal(p) * 0.022) < 0


# --- One car
def finish(a: Asset, c: Car, extra: Callable[[Fine, bool, Plan], None] | None = None, near: tuple[int, int] = (4400, 2900), far_: tuple[int, int] = (1150, 640)) -> Asset:
    f = sculpt(c)
    plan = Plan(c, f)
    b = plan.body
    white, covered = snow(c, plan)
    # The room within: the body set in by a hand's breadth of door and roof, from the bulkhead back.
    z = f.lo[2] + np.arange(f.f.shape[2]) * f.h
    y = f.lo[1] + np.arange(f.f.shape[1]) * f.h
    gy, gz = y[None, :, None], z[None, None, :]
    room = np.maximum(np.maximum(f.f + 0.06, gz - c.fire), c.floor - gy)
    if c.rear is not None:
        room = np.maximum(room, c.rear - gz)
    if c.shelf:
        room = np.maximum(room, -np.maximum(gz - c.shelf[0], gy - c.shelf[1]))
    inside_ = Field(room.astype(np.float32), f.lo, f.h)

    def draw(m: Fine, far: bool) -> None:
        paint = coats(c, plan, far)
        skin(m, f, far_[0] if far else near[0], "car", rgb(c.color, "car"), paint, far, wash=wash(c))
        holes = [Coat(k.fn, k.mat, k.rgb, 0.13, tag="hole") for k in paint[-len(plan.side) - 2 :]]
        lining = [Coat(lambda p: p[:, 1] - c.belt + 0.01, "plastic", rgb(c.hard), 0.2), Coat(lambda p: p[:, 1] - c.belt + 0.10, "cloth_plain", rgb(c.cloth, "cloth_plain"), 0.2),
                  Coat(lambda p: p[:, 1] - c.floor - 0.03, "cloth_plain", rgb("#5a5a60", "cloth_plain"), 0.2), Coat(lambda p: c.fire - 0.03 - p[:, 2], "rubber", BLACK, 0.2)]
        if c.shelf:
            lining.append(Coat(lambda p: np.maximum(p[:, 1] - c.shelf[1] - 0.012, p[:, 2] - c.shelf[0] + 0.02), "cloth_plain", rgb("#66676e", "cloth_plain"), 0.2))
        skin(m, inside_, 260 if far else 760, "cloth_plain", rgb(c.roofing, "cloth_plain"), [*lining, *holes], far, longest=0.7, inward=True, fine=6000)
        seals(m, c, plan, far)
        mouldings(m, c, plan, far)
        bumpers(m, c, plan, far)
        rng = np.random.default_rng(c.seed + 5)
        wells(m, c, plan, far, rng)
        for az in c.axles:
            for s in (1, -1):
                wheel(m, c, s * (c.wide - 0.125), az, far, rng)
        mirrors(m, c, plan, far)
        z0 = cabin.dash(m, c, far)
        cabin.wheel(m, c, z0, far)
        if c.seats:
            c.seats(m, c, far)
        hook = cabin.mirror(m, c, b.end(np.array([[0.0, plan.fore[:, 1].max() - 0.02]]), 1, 0.03)[0], far)
        if c.things:
            c.things(m, c, b, far, hook)
        rime(m, c, plan, far, covered)
        lay(m, white, far_[1] if far else near[1], "snow", drop=lambda p: f.at(p) + 0.6 * f.h, far=far)
        if not far:
            lamps(m, c, plan)
            wipers(m, c, plan)
            handles(m, c, plan)
            plate(m, c, plan)
            ledges(m, c, plan, rng)
            cabin.doors(m, c, b)
            if c.cards:
                cabin.belts(m, c, b, c.cards[0][0] - 0.02)
        else:
            hints(m, c, plan)
            if c.lifted:
                wipers(m, c, plan)
        if extra:
            extra(m, far, plan)
        polish(m)
    both(a, draw)
    a.pane = glazing(c, plan)
    half = c.half
    a.solid_poly([(-c.wide, -half + 0.12), (-c.wide + 0.2, -half), (c.wide - 0.2, -half), (c.wide, -half + 0.12), (c.wide, half), (-c.wide, half)], c.roof_y)
    return a


# --- The six
def van_seats(m: Fine, c: Car, far: bool) -> None:
    for s in (-1, 1):
        cabin.seat(m, s * 0.39, 0.80, 0.42, 0.25, c.cloth, far)
    cabin.seat(m, 0.12, 0.80, -0.62, 0.56, c.cloth, far, bench=True)
    cabin.seat(m, 0.0, 0.80, -1.50, 0.66, c.cloth, far, bench=True, high=0.30)


def van_things(m: Fine, c: Car, b: Body, far: bool, hook: tuple[float, float, float]) -> None:
    """Four children under ten live in here."""
    cabin.child_seat(m, 0.36, 0.80, -0.60, far)
    pillow(m, (-0.18, 0.86, -0.56), (0.18, 0.06, 0.17), "cloth_plain", plain("#8a4a3a", "cloth_plain"), 0.5, nu=8 if far else 12, nv=3)
    if far:
        return
    y = c.belt - 0.012
    # Crumbs, a lost crayon, a mitten on the dash; a paper cup in front of the passenger.
    rng = np.random.default_rng(4)
    for _ in range(26):
        x, z, r = rng.uniform(-0.15, 0.7), c.fire - rng.uniform(0.06, 0.3), rng.uniform(0.003, 0.008)
        block(m, (x - r, y - 0.02, z - r), (x + r, y + r - 0.002, z + r), "paper", plain("#b98a4a", "paper"))
    rod(m, [(-0.3, y + 0.004, 1.24), (-0.22, y + 0.004, 1.27)], 0.005, "paper", 6, plain("#2f7d3a", "paper"))
    pillow(m, (-0.52, y + 0.018, 1.20), (0.05, 0.02, 0.075), "wool", plain("#c23a30", "wool"), 0.8, turn=30, nu=10, nv=4)
    pillow(m, (-0.475, y + 0.018, 1.165), (0.016, 0.014, 0.035), "wool", plain("#c23a30", "wool"), 0.9, turn=70, nu=7, nv=3)
    rod(m, [(0.02, y - 0.02, 1.18), (0.02, y + 0.10, 1.18)], [0.028, 0.038], "paper", 10, plain("#d9d4c6", "paper"))
    cabin.air_tree(m, (hook[0], hook[1] - 0.07, hook[2]), "#2f8a3c", 0.5)
    # Books and a boot on the bench, a drawing stuck to the rear side window.
    cabin.book(m, (-0.38, 0.81, -0.55), (0.24, 0.012, 0.18), "#3a62a8", 20)
    cabin.book(m, (-0.36, 0.823, -0.53), (0.2, 0.01, 0.16), "#c8a030", -12)
    p = b.flank(np.array([[-1.44, 1.16], [-1.72, 1.14], [-1.73, 1.36], [-1.45, 1.38]]), 0.03) * (-1, 1, 1)
    white = plain("#e4e0d2", "paper")
    for f in ((0, 1, 2, 3), (3, 2, 1, 0)):
        put(m, p, [f], "paper", white, smooth=False)
    mark = lambda u0, v0, u1, v1, col, d: [put(m, np.array([p[0] + (p[1] - p[0]) * u + (p[3] - p[0]) * v + (d, 0, 0) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]), [g], "paper", plain(col, "paper"), smooth=False) for g in ((0, 1, 2, 3), (3, 2, 1, 0))]
    for d in (-0.002, 0.002):
        mark(0.1, 0.08, 0.9, 0.16, "#4f8a45", d)
        mark(0.15, 0.16, 0.45, 0.5, "#b8452f", d)
        mark(0.1, 0.5, 0.5, 0.56, "#6a4326", d)
        mark(0.68, 0.72, 0.86, 0.9, "#e0b53a", d)
        for u in (0.58, 0.68, 0.78, 0.88):
            mark(u, 0.16, u + 0.035, 0.42, "#3c5fa0", d)


def van() -> Asset:
    c = Car(length=4.72, wide=0.915, color="#6b1a20", wheel=0.325, axles=(1.45, -1.42), belt=1.0, roof=0.745, soft=0.12, bow=(0.22, 0.07), taper=0.05, hub="cast", slid=0.55, seed=3, wiped=True, crease=(0.80, 0.016), plate=0.80,
            low=[(-2.28, 0.21, 0.1), (2.16, 0.21, 0.1), (2.33, 0.34, 0.1), (2.36, 0.58, 0.14), (2.26, 0.79, 0.12), (1.98, 0.90, 0.6), (1.42, 1.02, 0.5), (1.2, 1.06), (-2.33, 1.06), (-2.36, 0.55, 0.2), (-2.34, 0.3, 0.1)],
            cabin=[(1.60, 0.95), (0.62, 1.60, 0.35), (0.28, 1.70, 0.7), (-1.88, 1.71, 0.5), (-2.19, 1.64, 0.14), (-2.34, 1.0, 0.3), (-2.3, 0.9), (1.4, 0.9)],
            windows=[[(1.02, 1.06, 0.02), (1.02, 1.165, 0.03), (0.60, 1.475, 0.10), (0.22, 1.565, 0.05), (0.20, 1.06, 0.05)], [(0.10, 1.06, 0.05), (0.12, 1.575, 0.05), (-0.92, 1.585, 0.05), (-0.92, 1.06, 0.05)],
                     [(-1.02, 1.06, 0.05), (-1.02, 1.585, 0.05), (-1.93, 1.555, 0.07), (-2.06, 1.08, 0.06)]],
            sail=[(1.02, 1.05), (1.02, 1.17), (1.19, 1.05, 0.02)], pillars=(-1.1, 0.24),
            screen=[(0.80, 1.02, 0.07), (0.665, 1.545, 0.08)], back=[(0.72, 1.10, 0.08), (0.62, 1.55, 0.09)],
            lamps=[([(0.0, 0.625), (0.43, 0.625, 0.02), (0.42, 0.735, 0.02), (0, 0.75)], "grille"), ([(0.47, 0.62, 0.02), (0.815, 0.625, 0.015), (0.815, 0.755, 0.015), (0.47, 0.745, 0.03)], "head"),
                   ([(0.832, 0.625, 0.015), (1.06, 0.64, 0.04), (1.04, 0.75, 0.04), (0.832, 0.755, 0.015)], "amber"), ([(0, 0.29), (0.6, 0.29, 0.03), (0.6, 0.35, 0.03), (0, 0.35)], "slot")],
            tails=[([(0.765, 0.68, 0.02), (0.96, 0.68, 0.03), (0.96, 0.80, 0.0), (0.765, 0.80, 0.0)], "red"), ([(0.765, 0.81), (0.96, 0.81), (0.96, 0.86), (0.775, 0.86)], "white"), ([(0.775, 0.87), (0.96, 0.87), (0.95, 1.02, 0.03), (0.795, 1.02, 0.02)], "red")],
            doors=[[(1.21, 1.02, 0.02), (1.17, 0.7, 0.3), (1.08, 0.36, 0.2), (0.92, 0.26, 0.08), (0.155, 0.26, 0.05), (0.155, 1.62, 0.06), (0.36, 1.605, 0.2), (0.63, 1.52, 0.1)],
                   [(0.155, 0.26, 0.05), (0.155, 1.62, 0.06), (-0.97, 1.63, 0.05), (-0.97, 0.26, 0.05)]],
            rail=(0.952, -0.99, -2.12), lids=[([(0.755, 0.62, 0.06), (0.755, 1.0, 0.1), (0.68, 1.625, 0.08)], "back"),
                  ([(-1.70, 0.80, 0.03), (-1.70, 0.93, 0.03), (-1.85, 0.93, 0.03), (-1.85, 0.80, 0.03)], "side"), ([(0.80, 1.44), (0.74, 1.9, 0.1), (0.66, 2.16, 0.1)], "top")],
            bumper=(0.36, 0.57, "#4d4e53"), moulding=(0.555, 0.07, "#48494d"), skirt=(0.50, "#54565b"), handles=([(0.30, 0.93), (0.02, 0.93)], "body"), mirror=(1.06, 1.085, "body"),
            fire=1.36, dash=0.52, floor=0.42, driver=0.39, cloth="#887e82", hard="#706b6d", roofing="#aba69e", cards=[(0.2, 1.05, "crank")], seats=van_seats, things=van_things, swept=0.42, brushed=[(0.74, 0.55, 0.2, 0.5)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, level=[(0.658, -0.42, 0.42, 0.012), (0.688, -0.42, 0.42, 0.012), (0.718, -0.41, 0.41, 0.012)], mat="plastic", tint=plain("#3b3c40"), far=far)
        aerial(m, 0.72, 1.32, 1.03, far=far)
        # Roof rails, the ends showing out of the snow.
        for s in (-1, 1):
            p = plan.body.march(np.array([[s * 0.56, 1.9, z] for z in (0.05, -1.80)]), np.tile((0.0, -1, 0), (2, 1)), 0.6)
            q = np.linspace(p[0], p[1], 5)
            rod(m, [p[0], p[0] + (0, 0.045, -0.05), *(q[1:-1] + (0, 0.05, 0)), p[1] + (0, 0.045, 0.05), p[1]], 0.012, "rubber", 4 if far else 7)
        if far:
            return
        exhaust(m, c, -0.45)
        # A bumper sticker, no word to be read, and one little hand on the rear glass.
        p = plan.tail.at(np.array([[-0.62, 0.42], [-0.34, 0.42], [-0.34, 0.50], [-0.62, 0.50]])) - (0, 0, 0.004)
        put(m, p, [(3, 2, 1, 0)], "paper", plain("#c9b23c", "paper"), smooth=False)
        p = plan.tail.at(np.array([[-0.60, 0.445], [-0.36, 0.445], [-0.36, 0.475], [-0.60, 0.475]])) - (0, 0, 0.0055)
        put(m, p, [(3, 2, 1, 0)], "paper", plain("#34406e", "paper"), smooth=False)
    return finish(Asset("van"), c, extra, near=(3500, 2100), far_=(900, 480))


def bench_seats(m: Fine, c: Car, far: bool) -> None:
    hip = c.floor + 0.27
    for s in (-1, 1):
        cabin.seat(m, s * 0.37, hip, 0.02, 0.29, c.cloth, far, high=0.30)
    cabin.seat(m, 0.0, hip, -0.86, 0.68, c.cloth, far, bench=True, rest=0.0 if c.shelf else 0.12, high=0.30)


def wagon_things(m: Fine, c: Car, b: Body, far: bool, hook: tuple[float, float, float]) -> None:
    """A nurse on nights, a man who mends everything, a girl who films."""
    # In the load space: a toolbox, a coil of cord, a blanket, a present that is not to be found.
    block(m, (-0.50, 0.62, -1.62), (-0.06, 0.80, -1.42), "paint", plain("#a02a22", "paint"), r=0.0 if far else 0.008)
    pillow(m, (0.38, 0.72, -1.55), (0.30, 0.10, 0.22), "wool", plain("#5c6b4a", "wool"), 0.6, nu=8 if far else 14, nv=4)
    cabin.present(m, (0.02, 0.62, -1.86), (0.42, 0.24, 0.26), "#2c6b4a", "#c8382e", 14, far)
    if far:
        return
    block(m, (-0.42, 0.80, -1.53), (-0.14, 0.825, -1.51), "chrome", CHROME, r=0.004)
    for k in range(3):
        a = np.linspace(0, 2 * np.pi, 13)
        rod(m, np.stack([-0.40 + (0.13 + 0.006 * k) * np.cos(a), np.full(13, 0.635 + 0.017 * k), -1.90 + (0.13 + 0.004 * k) * np.sin(a)], -1), 0.0085, "rubber", 5, plain("#c86a1c", "rubber"), caps=False)
    cabin.lanyard(m, (hook[0], hook[1], hook[2]))
    y = c.belt - 0.012
    cabin.cassette(m, (-0.26, y + 0.004, 0.80), 24)
    cabin.cassette(m, (-0.17, y + 0.012, 0.77), -38)
    # Her cup, his folded map, a roll of tape for the lights.
    rod(m, [(-0.05, y - 0.012, 0.82), (-0.05, y + 0.12, 0.82), (-0.05, y + 0.145, 0.82)], [0.035, 0.037, 0.030], "metal", 12, (0.32, 0.36, 0.42, 0))
    block(m, (-0.62, y + 0.0, 0.72), (-0.42, y + 0.012, 0.84), "paper", plain("#cfc9a8", "paper"))
    block(m, (-0.61, y + 0.012, 0.74), (-0.50, y + 0.014, 0.83), "paper", plain("#7d9a86", "paper"))


def wagon() -> Asset:
    c = Car(length=4.92, wide=0.895, color="#2b3d55", wheel=0.32, axles=(1.52, -1.27), belt=0.925, roof=0.70, soft=0.05, bow=(0.07, 0.05), taper=0.02, hub="disc", slid=0.3, seed=9, frost=0.8, plate=0.72, crease=(0.875, 0.012), lifted=True,
            low=[(-2.3, 0.23, 0.08), (2.2, 0.23, 0.08), (2.40, 0.36, 0.1), (2.43, 0.62, 0.2), (2.41, 0.81, 0.05), (2.33, 0.85, 0.12), (1.17, 0.945, 1.5), (0.9, 0.95), (-2.38, 0.95), (-2.44, 0.60, 0.2), (-2.40, 0.34, 0.1)],
            cabin=[(1.17, 0.90), (0.52, 1.365, 0.12), (0.3, 1.43, 0.6), (-2.05, 1.45, 0.5), (-2.22, 1.40, 0.07), (-2.42, 0.93, 0.3), (-2.36, 0.8), (1.0, 0.8)],
            windows=[[(0.79, 0.97, 0.03), (0.43, 1.295, 0.07), (0.13, 1.345, 0.035), (0.11, 0.97, 0.03)], [(0.03, 0.97, 0.03), (0.03, 1.352, 0.035), (-0.78, 1.357, 0.035), (-0.86, 0.97, 0.03)], [(-0.95, 0.97, 0.03), (-0.88, 1.357, 0.035), (-1.97, 1.352, 0.05), (-2.15, 0.98, 0.05)]],
            screen=[(0.765, 0.958, 0.05), (0.64, 1.315, 0.05)], back=[(0.73, 0.99, 0.05), (0.63, 1.325, 0.06)],
            lamps=[([(0.0, 0.575), (0.44, 0.575, 0.01), (0.44, 0.785, 0.01), (0, 0.79)], "grille"), ([(0.455, 0.56, 0.01), (0.89, 0.56, 0.02), (0.89, 0.80, 0.02), (0.455, 0.80, 0.01)], "chrome"),
                   ([(0.475, 0.655, 0.012), (0.655, 0.655, 0.012), (0.655, 0.782, 0.012), (0.475, 0.782, 0.012)], "head"), ([(0.675, 0.655, 0.012), (0.85, 0.655, 0.012), (0.85, 0.782, 0.012), (0.675, 0.782, 0.012)], "head"),
                   ([(0.475, 0.58, 0.01), (0.85, 0.58, 0.01), (0.85, 0.638, 0.01), (0.475, 0.638, 0.01)], "amber")],
            tails=[([(0.745, 0.60, 0.02), (0.90, 0.60, 0.02), (0.90, 0.92, 0.02), (0.745, 0.92, 0.02)], "chrome"), ([(0.762, 0.71, 0.01), (0.888, 0.71, 0.01), (0.888, 0.905, 0.01), (0.762, 0.905, 0.01)], "red"), ([(0.762, 0.62, 0.01), (0.888, 0.62, 0.01), (0.888, 0.695, 0.01), (0.762, 0.695, 0.01)], "white")],
            doors=[[(0.985, 0.955, 0.02), (0.985, 0.42, 0.2), (0.90, 0.26, 0.08), (0.075, 0.26, 0.04), (0.075, 1.385, 0.04), (0.34, 1.385, 0.15), (0.50, 1.33, 0.06)],
                   [(0.075, 0.26, 0.04), (0.075, 1.385, 0.04), (-0.82, 1.39, 0.04), (-0.92, 0.95, 0.1), (-0.90, 0.72, 0.2), (-0.76, 0.40, 0.2), (-0.72, 0.26, 0.05)]],
            lids=[([(0.715, 0.56, 0.03), (0.735, 0.96, 0.1), (0.66, 1.375, 0.05)], "back"), ([(-1.72, 0.90, 0.02), (-1.85, 0.90, 0.02), (-1.85, 0.79, 0.02), (-1.72, 0.79, 0.02)], "side"), ([(0.80, 1.12), (0.80, 2.20, 0.05), (0.76, 2.31, 0.05)], "top")],
            bumper=(0.385, 0.52, "chrome"), chrome_edge=True, wood=[(2.18, 0.505, 0.03), (2.18, 0.745, 0.03), (1.1, 0.855, 0.1), (-2.28, 0.86, 0.03), (-2.28, 0.505, 0.03)], handles=([(0.22, 0.893), (-0.68, 0.893)], "chrome"),
            mirror=(0.70, 0.985, "chrome"), fire=1.0, floor=0.32, dash=0.42, cloth="#707e95", hard="#576578", roofing="#9ca2a8", spokes=(-12, 192), cards=[(0.1, 0.85, "crank"), (-0.8, 0.0, "crank")], seats=bench_seats, things=wagon_things,
            shelf=(-1.24, 0.62), brushed=[(0.72, 0.35, 0.18, 0.40)], swept=0.0)

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, upright=[(s, 0.583, 0.775, 0.008) for s in np.arange(0.0, 0.43, 0.042)], level=[(0.68, -0.435, 0.435, 0.012)], tint=(0.3, 0.3, 0.3, 0), far=far)
        aerial(m, -0.66, 1.42, 0.93, far=far)
        if far:
            return
        # Boards framed in paler wood.
        p = plan.body.flank(curved(c.wood, 0.2, 3))
        p, n = round_the(plan.body, p)
        arch = c.wheel * c.arch + 0.02
        keep = np.all([np.hypot(p[:, 1] - c.wheel, p[:, 2] - az) > arch for az in c.axles], 0)
        runs = np.split(np.arange(len(p)), np.flatnonzero(np.diff(keep.astype(int))) + 1)
        for run in runs:
            if not keep[run[0]] or len(run) < 2:
                continue
            for s in (1, -1):
                q, k = (p[run], n[run]) if s > 0 else ((p[run] * (-1, 1, 1))[::-1], (n[run] * (-1, 1, 1))[::-1])
                ribbon(m, q, k, [(0.013, -0.003), (0.0, 0.008), (-0.013, -0.003)], "trim", plain("#b9a070", "trim"), closed=False)
        exhaust(m, c, -0.5)
        for s in (-1, 1):
            zs = (0.0, -0.65, -1.3, -1.85)
            q = plan.body.march(np.array([[s * 0.53, 1.6, z] for z in zs]), np.tile((0.0, -1, 0), (4, 1)), 0.5)
            for o in q:
                block(m, o - (0.018, 0.01, 0.028), o + (0.018, 0.062, 0.028), "chrome", (0.4, 0.4, 0.4, 0), r=0.006)
            rod(m, q + (0, 0.07, 0), 0.012, "chrome", 7)
    return finish(Asset("wagon"), c, extra, near=(3900, 2300), far_=(980, 500))


def old_things(m: Fine, c: Car, b: Body, far: bool, hook: tuple[float, float, float]) -> None:
    """Somebody's grandmother's car, whoever drives it now: a crocheted cover on the shelf, a present belted in behind."""
    hip = c.floor + 0.27
    cabin.present(m, (-0.36, hip + 0.01, -0.80), (0.36, 0.30, 0.30), "#a82a30", "#d9c98a", 10, far)
    if far:
        return
    cabin.present(m, (-0.32, hip + 0.313, -0.82), (0.22, 0.10, 0.20), "#e2ddcf", "#2f6a48", -14)
    y = c.shelf[1]
    pillow(m, (0.28, y + 0.055, -1.26), (0.13, 0.05, 0.075), "wool", plain("#c9a0a8", "wool"), 0.5, nu=14, nv=5)
    pillow(m, (0.28, y + 0.11, -1.26), (0.05, 0.03, 0.02), "paper", plain("#efeee8", "paper"), 0.8, nu=9, nv=4)
    cabin.book(m, (-0.30, y + 0.005, -1.27), (0.22, 0.025, 0.16), "#7a5a3a", 25)
    cabin.air_tree(m, (hook[0], hook[1] - 0.07, hook[2]), "#3f7a3a", 0.35)
    d = c.belt - 0.012
    block(m, (-0.60, d, 0.72), (-0.44, d + 0.05, 0.80), "cloth_plain", plain("#4a3528", "cloth_plain"), r=0.01)
    pillow(m, (0.52, d + 0.018, 0.80), (0.045, 0.016, 0.09), "wool", plain("#3a3a40", "wool"), 0.7, turn=60, nu=10, nv=3)


OLD = Car(length=4.95, wide=0.90, color="#5f7690", wheel=0.315, axles=(1.52, -1.30), belt=0.92, roof=0.685, soft=0.055, bow=(0.07, 0.06), taper=0.02, hub="wire", slid=0.36, seed=14, plate=0.71, crease=(0.80, 0.012),
          low=[(-2.32, 0.23, 0.08), (2.2, 0.23, 0.08), (2.41, 0.36, 0.1), (2.45, 0.60, 0.2), (2.42, 0.80, 0.05), (2.33, 0.84, 0.12), (1.08, 0.935, 1.5), (-1.35, 0.95, 1.0), (-2.34, 0.905, 0.15), (-2.45, 0.85, 0.06), (-2.46, 0.60, 0.2), (-2.42, 0.34, 0.1)],
          cabin=[(1.12, 0.88), (0.44, 1.345, 0.12), (0.2, 1.405, 0.6), (-0.92, 1.415, 0.6), (-1.13, 1.365, 0.14), (-1.62, 0.90), (-1.5, 0.8), (1.0, 0.8)],
          windows=[[(0.74, 0.965, 0.03), (0.37, 1.275, 0.07), (0.06, 1.325, 0.035), (0.04, 0.965, 0.03)], [(-0.04, 0.965, 0.03), (-0.02, 1.33, 0.035), (-0.70, 1.327, 0.06), (-0.86, 1.2, 0.08), (-0.88, 0.965, 0.03)]],
          screen=[(0.76, 0.955, 0.05), (0.63, 1.29, 0.05)], back=[(0.70, 0.985, 0.05), (0.58, 1.29, 0.06)],
          lamps=[([(0.0, 0.565), (0.36, 0.565, 0.01), (0.36, 0.785, 0.01), (0, 0.80)], "grille"), ([(0.40, 0.56, 0.01), (0.88, 0.56, 0.02), (0.88, 0.795, 0.02), (0.40, 0.795, 0.01)], "chrome"),
                 ([(0.42, 0.61, 0.012), (0.625, 0.61, 0.012), (0.625, 0.768, 0.012), (0.42, 0.768, 0.012)], "head"), ([(0.645, 0.61, 0.012), (0.83, 0.61, 0.012), (0.83, 0.768, 0.012), (0.645, 0.768, 0.012)], "head"),
                 ([(0.90, 0.575, 0.012), (1.08, 0.575, 0.012), (1.06, 0.785, 0.012), (0.90, 0.785, 0.012)], "amber")],
          tails=[([(0.36, 0.60, 0.02), (1.02, 0.60, 0.02), (1.02, 0.84, 0.02), (0.36, 0.84, 0.02)], "chrome"), ([(0.38, 0.62, 0.012), (0.56, 0.62, 0.012), (0.56, 0.82, 0.012), (0.38, 0.82, 0.012)], "white"), ([(0.58, 0.62, 0.012), (1.0, 0.62, 0.012), (1.0, 0.82, 0.012), (0.58, 0.82, 0.012)], "red")],
          doors=[[(0.945, 0.945, 0.02), (0.955, 0.42, 0.2), (0.88, 0.26, 0.08), (0.005, 0.26, 0.04), (0.005, 1.365, 0.04), (0.28, 1.36, 0.15), (0.44, 1.305, 0.06)],
                 [(0.005, 0.26, 0.04), (0.005, 1.365, 0.04), (-0.74, 1.365, 0.08), (-0.92, 1.2, 0.1), (-0.955, 0.94, 0.1), (-0.92, 0.72, 0.2), (-0.78, 0.40, 0.2), (-0.74, 0.26, 0.05)]],
          lids=[([(0.80, -1.60), (0.80, -2.30, 0.06), (0.74, -2.40, 0.06)], "top"), ([(0.80, 1.06), (0.80, 2.20, 0.05), (0.76, 2.31, 0.05)], "top"), ([(-1.82, 0.88, 0.02), (-1.95, 0.88, 0.02), (-1.95, 0.77, 0.02), (-1.82, 0.77, 0.02)], "side")],
          bumper=(0.385, 0.52, "chrome"), moulding=(0.57, 0.028, "chrome"), chrome_edge=True, vinyl="#27303c", handles=([(0.15, 0.875), (-0.76, 0.875)], "chrome"), mirror=(0.65, 0.98, "chrome"),
          fire=0.94, floor=0.32, dash=0.40, cloth="#755056", hard="#624548", roofing="#a2989c", spokes=(-12, 192), cards=[(0.05, 0.8, "crank"), (-0.85, -0.05, "crank")], seats=bench_seats, things=old_things, shelf=(-1.14, 0.93),
          brushed=[(-0.70, 0.30, 0.18, 0.36)])


def sedan_old() -> Asset:
    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, OLD, plan, upright=[(s, 0.575, 0.785, 0.013) for s in np.arange(0.0, 0.35, 0.029)], far=far)
        aerial(m, 0.64, 1.38, 0.92, far=far)
        if far:
            return
        exhaust(m, OLD, -0.5)
    return finish(Asset("sedan_old"), OLD, extra, near=(4300, 2800), far_=(1060, 580))


def new_seats(m: Fine, c: Car, far: bool) -> None:
    hip = c.floor + 0.25
    for s in (-1, 1):
        cabin.seat(m, s * 0.37, hip, 0.12, 0.25, c.cloth, far, high=0.31, flutes=0.0)
    cabin.seat(m, 0.0, hip, -0.80, 0.66, c.cloth, far, bench=True, rest=0.12, high=0.30, flutes=0.0)


def new_things(m: Fine, c: Car, b: Body, far: bool, hook: tuple[float, float, float]) -> None:
    """Retired teachers: books on the back seat, letters on the shelf, an ice scraper that is always where it should be."""
    if far:
        return
    hip, y = c.floor + 0.25, c.belt - 0.012
    for i, (w, h, col, t) in enumerate(((0.24, 0.045, "#7a2e2a", 8), (0.22, 0.035, "#2f4a6a", -6), (0.20, 0.05, "#5a6a3a", 14), (0.18, 0.03, "#b08a3c", -10))):
        cabin.book(m, (0.36, hip + 0.012 + (0, 0.046, 0.082, 0.133)[i], -0.76), (w, h, 0.17), col, t)
    cabin.scraper(m, (-0.62, y + 0.03, 0.95), (-0.22, y + 0.02, 0.86))
    block(m, (-0.40, c.shelf[1] + 0.002, -1.36), (-0.18, c.shelf[1] + 0.012, -1.22), "paper", plain("#e6e0ce", "paper"))
    block(m, (-0.36, c.shelf[1] + 0.012, -1.34), (-0.12, c.shelf[1] + 0.022, -1.24), "paper", plain("#d8c9c0", "paper"))
    pillow(m, (0.05, c.shelf[1] + 0.06, -1.27), (0.16, 0.06, 0.09), "plaid", (0.5, 0.5, 0.5, 0), 0.6, nu=14, nv=4)
    rod(m, [(0.10, y - 0.01, 0.92), (0.10, y + 0.09, 0.92)], [0.030, 0.036], "plastic", 11, plain("#2f4d3f"))
    rod(m, [(0.02, hook[1], hook[2]), (0.02, hook[1] - 0.11, hook[2])], 0.0015, "plastic", 3, plain("#c8a84a"))
    pillow(m, (0.02, hook[1] - 0.13, hook[2]), (0.02, 0.022, 0.02), "chrome", (0.5, 0.36, 0.12, 0), 1.0, nu=8, nv=5)


def sedan_new() -> Asset:
    c = Car(length=4.84, wide=0.915, color="#1f4a3a", wheel=0.315, axles=(1.45, -1.29), belt=0.93, roof=0.63, soft=0.18, bow=(0.29, 0.22), taper=0.07, flare=0.012, hub="cast", slid=0.5, seed=21, wiped=True, crease=(0.74, 0.012), plate=0.635, arch=1.17,
            low=[(-2.25, 0.22, 0.12), (2.15, 0.22, 0.12), (2.38, 0.34, 0.14), (2.42, 0.52, 0.2), (2.31, 0.72, 0.3), (1.95, 0.84, 0.8), (1.15, 0.96, 1.5), (-1.4, 1.0, 1.5), (-2.15, 0.99, 0.5), (-2.39, 0.89, 0.12), (-2.42, 0.56, 0.3), (-2.36, 0.32, 0.12)],
            cabin=[(1.34, 0.86), (0.42, 1.335, 0.9), (0.02, 1.43, 1.2), (-0.45, 1.435, 1.4), (-1.02, 1.345, 1.4), (-1.85, 0.93), (-1.7, 0.8), (1.2, 0.8)],
            windows=[[(0.86, 0.985, 0.02), (0.86, 1.02, 0.02), (0.44, 1.245, 0.3), (0.06, 1.335, 0.03), (0.05, 0.985, 0.03)], [(-0.04, 0.985, 0.03), (-0.03, 1.342, 0.03), (-0.42, 1.342, 0.5), (-0.86, 1.24, 0.5), (-1.14, 1.06, 0.05), (-1.10, 0.99, 0.04)]],
            sail=[(0.86, 0.98), (0.86, 1.03), (0.97, 0.98, 0.01)], pillars=(-0.06, 0.07),
            screen=[(0.775, 0.965, 0.07), (0.60, 1.285, 0.10)], back=[(0.70, 1.035, 0.08), (0.545, 1.30, 0.12)],
            lamps=[([(0.0, 0.60), (0.25, 0.605, 0.03), (0.23, 0.675, 0.03), (0, 0.685)], "grille"), ([(0.42, 0.615, 0.04), (0.70, 0.60, 0.2), (0.86, 0.615, 0.03), (0.90, 0.735, 0.03), (0.70, 0.735, 0.2), (0.45, 0.68, 0.04)], "head"),
                   ([(0.88, 0.62, 0.02), (1.08, 0.66, 0.05), (1.06, 0.75, 0.04), (0.92, 0.74, 0.02)], "amber"), ([(0, 0.30), (0.42, 0.30, 0.03), (0.40, 0.385, 0.03), (0, 0.39)], "slot"), ([(0.56, 0.31, 0.03), (0.72, 0.31, 0.03), (0.72, 0.38, 0.03), (0.56, 0.38, 0.03)], "head")],
            tails=[([(0.66, 0.70, 0.02), (1.08, 0.70, 0.07), (1.08, 0.86, 0.05), (0.67, 0.89, 0.03)], "red"), ([(0.47, 0.715, 0.04), (0.645, 0.705, 0.01), (0.652, 0.885, 0.01), (0.50, 0.87, 0.06)], "white")],
            doors=[[(1.02, 0.965, 0.02), (1.05, 0.7, 0.3), (1.0, 0.42, 0.2), (0.90, 0.26, 0.08), (0.0, 0.26, 0.05), (0.005, 1.375, 0.05), (0.42, 1.30, 0.4)],
                   [(0.0, 0.26, 0.05), (0.005, 1.375, 0.05), (-0.42, 1.38, 0.5), (-0.88, 1.28, 0.5), (-1.20, 1.07, 0.06), (-1.10, 0.86, 0.2), (-0.92, 0.55, 0.3), (-0.74, 0.26, 0.05)]],
            lids=[([(-1.78, 0.93, 0.03), (-1.93, 0.93, 0.03), (-1.93, 0.80, 0.03), (-1.78, 0.80, 0.03)], "side"), ([(0.72, 1.20), (0.70, 1.8, 0.4), (0.48, 2.18, 0.1)], "top"), ([(0.68, 0.70, 0.02), (0.70, 1.1)], "back")],
            bumper=(0.33, 0.54, "body"), moulding=(0.525, 0.045, "#1a3f31"), handles=([(0.16, 0.865), (-0.80, 0.865)], "body"), mirror=(0.885, 1.005, "body"),
            fire=1.12, floor=0.32, dash=0.50, cloth="#a09582", hard="#807663", roofing="#b0a89c", cards=[(0.06, 0.85, "switch"), (-0.95, -0.05, "switch")], seats=new_seats, things=new_things, shelf=(-1.10, 0.97), swept=0.42, brushed=[(0.55, 0.36, 0.26, 0.34)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, level=[(0.632, -0.24, 0.24, 0.010), (0.654, -0.23, 0.23, 0.010)], mat="plastic", tint=plain("#303236"), far=far)
        if not far:
            exhaust(m, c, -0.55, 0.26)
    return finish(Asset("sedan_new"), c, extra)


def pickup_seats(m: Fine, c: Car, far: bool) -> None:
    cabin.seat(m, 0.0, 0.92, 0.10, 0.74, c.cloth, far, bench=True, rest=0.0, high=0.33)


def pickup_things(m: Fine, c: Car, b: Body, far: bool, hook: tuple[float, float, float]) -> None:
    """A father at weekends: pizza gone cold, work gloves, a small helmet with stickers on it."""
    block(m, (-0.52, 0.935, -0.02), (-0.12, 0.98, 0.36), "paper", plain("#c9b48e", "paper"), r=0 if far else 0.003)
    pillow(m, (0.06, 1.0, 0.14), (0.11, 0.085, 0.13), "plastic", plain("#c83a72"), 0.85, nu=9 if far else 16, nv=4 if far else 7)
    if far:
        return
    block(m, (-0.42, 0.9795, 0.06), (-0.22, 0.9815, 0.26), "paper", plain("#a83a28", "paper"))
    for i, (x, z, col) in enumerate(((0.16, 0.18, "#e8d44a"), (0.05, 0.268, "#e4e4e0"), (0.0, 0.02, "#4aa0c8"))):
        pillow(m, (x if i != 2 else 0.01, 1.03, z), (0.016, 0.016, 0.004 if i else 0.016), "paper", plain(col, "paper"), 1.0, nu=8, nv=4)
    y = c.belt - 0.012
    for x, z, t in ((-0.45, 0.92, 20), (-0.36, 0.86, 65)):
        pillow(m, (x, y + 0.02, z), (0.05, 0.02, 0.085), "cloth_plain", plain("#b08a4a", "cloth_plain"), 0.7, turn=t, nu=10, nv=4)
    rod(m, [(0.0, y - 0.01, 0.90), (0.0, y + 0.10, 0.90)], [0.028, 0.036], "paper", 10, plain("#d8d2c4", "paper"))
    cabin.air_tree(m, (hook[0], hook[1] - 0.07, hook[2]), "#c8b43a", 0.4)


def pickup() -> Asset:
    c = Car(length=5.25, wide=0.96, color="#8a2a22", wheel=0.365, axles=(1.62, -1.55), belt=1.14, roof=0.735, soft=0.065, bow=(0.08, 0.03), taper=0.02, hub="disc", slid=0.34, seed=28, plate=0.80, crease=(1.03, 0.012), snow=0.12, flare=0.014,
            low=[(-2.48, 0.40, 0.08), (2.38, 0.36, 0.08), (2.56, 0.46, 0.08), (2.58, 0.80, 0.2), (2.55, 1.0, 0.06), (2.44, 1.05, 0.15), (1.28, 1.155, 1.5), (0.9, 1.16), (-2.55, 1.16, 0.04), (-2.60, 0.80, 0.3), (-2.58, 0.48, 0.08)],
            cabin=[(1.24, 1.08), (0.64, 1.69, 0.16), (0.38, 1.775, 0.6), (-0.45, 1.785, 0.4), (-0.59, 1.72, 0.08), (-0.66, 1.1), (-0.6, 0.95), (1.1, 0.95)],
            windows=[[(0.87, 1.20, 0.03), (0.56, 1.60, 0.08), (0.28, 1.69, 0.06), (-0.32, 1.695, 0.05), (-0.36, 1.20, 0.04)]],
            screen=[(0.80, 1.175, 0.06), (0.675, 1.635, 0.07)], back=[(0.62, 1.26, 0.06), (0.57, 1.63, 0.07)],
            lamps=[([(0.0, 0.70), (0.91, 0.70, 0.02), (0.91, 0.99, 0.02), (0, 0.99)], "chrome"), ([(0.0, 0.72), (0.50, 0.72, 0.012), (0.50, 0.97, 0.012), (0, 0.97)], "grille"),
                   ([(0.53, 0.82, 0.015), (0.86, 0.82, 0.015), (0.86, 0.97, 0.015), (0.53, 0.97, 0.015)], "head"), ([(0.53, 0.722, 0.012), (0.87, 0.722, 0.012), (0.87, 0.80, 0.012), (0.53, 0.80, 0.012)], "amber")],
            tails=[([(0.80, 0.80, 0.0), (0.985, 0.80, 0.0), (0.985, 1.08, 0.015), (0.80, 1.08, 0.015)], "red"), ([(0.80, 0.70, 0.015), (0.985, 0.70, 0.015), (0.985, 0.785, 0.0), (0.80, 0.785, 0.0)], "white")],
            doors=[[(1.04, 1.17, 0.02), (1.05, 0.6, 0.2), (0.97, 0.45, 0.08), (-0.435, 0.45, 0.05), (-0.43, 1.735, 0.07), (0.30, 1.73, 0.3), (0.62, 1.63, 0.08)]],
            lids=[([(0.775, 0.66, 0.02), (0.775, 1.4)], "back"), ([(0.86, 1.22), (0.86, 2.35, 0.05), (0.82, 2.46, 0.05)], "top"),
                  ([(-0.92, 1.04, 0.03), (-1.08, 1.04, 0.03), (-1.08, 0.90, 0.03), (-0.92, 0.90, 0.03)], "side")],
            bumper=(0.46, 0.62, "chrome"), moulding=(0.72, 0.034, "chrome"), skirt=(0.70, "#c8bea6"), chrome_edge=False, bed=(-2.50, -0.78, 0.72), handles=([(-0.28, 1.075)], "chrome"), mirror=(0.80, 1.215, "chrome"),
            fire=1.08, rear=-0.56, floor=0.62, dash=0.42, driver=0.38, cloth="#877560", hard="#6b5c4e", roofing="#9e978a", spokes=(-12, 192, 270), cards=[(-0.35, 0.85, "crank")], seats=pickup_seats, things=pickup_things, brushed=[(0.72, 0.62, 0.18, 0.36)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, upright=[(s, 0.725, 0.965, 0.008) for s in np.arange(0.06, 0.5, 0.075)], level=[(0.843, -0.5, 0.5, 0.022)], far=far)
        aerial(m, 0.72, 1.42, 1.13, far=far)
        if not far:
            exhaust(m, c, -0.6, 0.40)
        # A shovel standing in the bed, left there since the drive.
        m.push((0.5, 1.3, 0.74), pitch=-38, roll=8, scale=0.92)
        m.tube([(0, 0, 0), (0, 0, 1.02)], 0.016, "wood_raw", 3 if far else 7)
        m.tube([(-0.06, 0, 1.1), (-0.05, 0, 1.03), (0, 0, 1.0), (0.05, 0, 1.03), (0.06, 0, 1.1)], 0.011, "rubber", 3 if far else 6)
        m.tube([(-0.065, 0, 1.1), (0.065, 0, 1.1)], 0.014, "rubber", 3 if far else 7)
        m.pop()
    return finish(Asset("pickup"), c, extra, near=(5800, 3700))


def sedan_buried() -> Asset:
    """Only the shape of a car, a bit of one wing and its lamp, and an aerial. Nobody has been out for days."""
    a = Asset("sedan_buried")
    c = replace(OLD, seed=33)
    f = sculpt(c)
    plan = Plan(c, f)
    h = 0.05
    x, z = np.arange(-1.9, 1.901, h), np.arange(-3.4, 3.401, h)
    gx, gz = np.meshgrid(x, z, indexing="ij")
    top = np.zeros_like(gx)
    for v in np.arange(0, 1.5, 0.02):
        top[f.at(np.stack([gx.ravel(), np.full(gx.size, v), gz.ravel()], -1)).reshape(gx.shape) < 0] = v
    # Snow leans against it as steeply as it will lie, more on the side the wind came from.
    hill = top.copy()
    for _ in range(40):
        for ax, way, drop in ((0, 1, 0.105), (0, -1, 0.062), (1, 1, 0.09), (1, -1, 0.09)):
            hill = np.maximum(hill, np.roll(hill, way, ax) - drop)
    rng = np.random.default_rng(2)
    n = clay.noise((*gx.shape, 1), 0.7, h, rng)[..., 0] + 0.4 * clay.noise((*gx.shape, 1), 0.25, h, rng)[..., 0]
    hill = soft(hill, 2)
    hill = hill + (0.17 + 0.045 * n) * np.clip(hill / 0.35, 0, 1) - 0.03
    # The street side of the nose was brushed bare when something passed.
    gone = np.exp(-(((gx - 0.98) / 0.36) ** 2 + ((gz - 2.35) / 0.50) ** 2))
    hill = hill * (1 - 0.76 * np.clip(gone * 1.6 - 0.15, 0, 1))
    hill[[0, -1]] = hill[:, [0, -1]] = -0.05

    def draw(m: Fine, far: bool) -> None:
        g = Field((np.arange(-0.2, 2.0, h)[None, :, None] - hill[:, None]).astype(np.float32) * 0.75, np.array([x[0], -0.2, z[0]]), h)
        lay(m, g, 900 if far else 5200, "snow", drop=lambda p: p[:, 1] + 0.03)
        skin(m, f, 420 if far else 4200, "car", rgb(c.color, "car"), coats(c, plan, far), far, wash=wash(c), drop=lambda p: g.at(p) + 0.09)
        rest = Fine()
        bumpers(rest, c, plan, far)
        mouldings(rest, c, plan, far)
        wells(rest, c, plan, far, np.random.default_rng(3))
        if not far:
            lamps(rest, c, plan)
            bars(rest, c, plan, upright=[(s, 0.575, 0.785, 0.013) for s in np.arange(0.0, 0.35, 0.029)])
        wheel(rest, c, c.wide - 0.125, c.axles[0], far, np.random.default_rng(3))
        # Only what is not deep under it.
        v = np.vstack(rest.verts)
        deep = g.at(np.stack([v[:, 0], v[:, 2], -v[:, 1]], -1)) < -0.06
        for i, face in enumerate(rest.faces):
            if not deep[list(face)].all():
                m.add(v[list(face)], [range(len(face))], rest.mats[i], rest.tints[i], rest.uvs[i], rest.smooth[i])
        if not far:
            aerial(m, 0.64, 1.35, 1.0, 0.8)
            m.box((0.655, -1.27, 1.7), (0.66, -1.17, 1.76), "wool", plain("#b03030", "wool"))
    both(a, draw)
    a.solid_box(-1.1, -2.6, 1.05, 2.6, 1.4)
    return a


ASSETS = [van, wagon, sedan_old, sedan_new, pickup, sedan_buried]
