"""Cars of about 1984 to 1998, nobody's make, after a night of snow. The middle of the car stands on the origin, nose toward -y.

A car is a Form (car_body.py): two outlines seen from the side, its section, its plan. The metal is laid from that as a few plates whose faces keep to every line on it, with real shut lines between them.
Windows, arches and lamps are openings, each finished with a moulding along its exact outline (car_parts.py). Behind the windows stands a cabin (car_cabin.py); wheels are in car_wheel.py; on top lies the
night's snow (car_snow.py). Glass is the asset's `pane`; without it, rime at its edges says where it is.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import car_cabin as cabin
from car_body import Form, Plates, Shell, Wall
from car_cabin import pillow
from car_parts import (
    bank,
    block,
    curved,
    ease,
    fill,
    frost,
    heap,
    loaf,
    pat,
    polish,
    put,
    ribbon,
    rim,
    rod,
    round_the,
    sheet,
    within,
)
from car_room import DEEP, Room
from car_seen import unseen
from car_snow import load
from car_wheel import wheel
from shape import (
    Array,
    Asset,
    Field,
    Fine,
    Fn,
    blender,
    both,
    clay,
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
    form: Form
    color: str
    wheel: float = 0.315
    belt: float = 0.9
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
    """Other shut lines: closed ones from the side ("side"), open ones from above ("top") or on the tail below ("back") and beside the rear window ("hatch"), or round nose and tail ("nose", "tail")."""
    rail: tuple[float, float, float] | None = None
    """What a sliding door runs in: its height, from z, to z."""
    levels: tuple[float, ...] = ()
    """Heights at which the flank bends, so that faces keep to them."""
    bumper: tuple[float, float, str] = (0.36, 0.54, "body")
    """From, to, and chrome, grey or body."""
    moulding: tuple[float, float, str] | None = None
    """Along the flank: middle, width, and chrome or a colour."""
    skirt: tuple[float, str] | None = None
    """Everything lower than this in another colour."""
    wood: Line | None = None
    vinyl: str | None = None
    chrome_edge: bool = False
    hub: str = "cover"
    hub_color: tuple[float, ...] = (0.28, 0.28, 0.285, 0.0)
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
    tunnel: float = 0.13
    """How high the floor rises over the shaft."""
    stick: float = 0.0
    """Where (z) the gear lever stands on it; none: it is on the column."""
    cards: list[tuple[float, float, str]] = field(default_factory=list)
    seats: Callable[[Fine, Car, bool], None] | None = None
    things: Callable[[Fine, Car, Shell, bool, tuple[float, float, float]], None] | None = None
    # --- The night's weather
    slid: float = 0.5
    """How much of the windscreen the snow has left."""
    wiped: bool = False
    """Driven this evening: the wipers' two fans are clear, frozen slush lies round them."""
    warm: float = 0.0
    """How far the bonnet has melted its snow since."""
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
        return self.form.half

    @property
    def wide(self) -> float:
        return self.form.wide

    @property
    def axles(self) -> tuple[float, float]:
        return self.form.axles

    @property
    def roof_y(self) -> float:
        return max(p[1] for p in self.form.cabin)

    @property
    def middle(self) -> float:
        return sum(p[0] for p in self.form.cabin) / len(self.form.cabin)


CHROME = (0.5, 0.5, 0.5, 0.0)
BLACK = (0.42, 0.42, 0.42, 0.0)
"""On rubber."""


# --- Openings, gaps and paint
class Turn:
    """The nose (1) or tail (-1) unrolled: a place is (s, y), s metres along the metal from the middle, on round the corner and down the flank; less than nothing on the other side."""

    def __init__(self, wall: Wall, sign: int) -> None:
        self.wall, self.sign = wall, sign

    def at(self, q: Array) -> Array:
        q = np.asarray(q, float)
        p = self.wall.at(self.wall.turn(np.stack([np.abs(q[..., 0]), q[..., 1]], -1), self.sign))
        return p * np.stack([np.where(q[..., 0] < 0, -1, 1), np.ones(q.shape[:-1]), np.ones(q.shape[:-1])], -1)


class Plan:
    """Every outline on a car, ready both to be cut and to be followed."""

    def __init__(self, c: Car) -> None:
        self.c, self.body = c, Shell(c.form, c.wheel)
        self.plates = {far: Plates(self.body, far) for far in (False, True)}
        wall = self.plates[False].wall
        self.nose, self.tail = Turn(wall, 1), Turn(wall, -1)
        self.side = [curved(w, 0.45, 4) for w in c.windows]
        self._far = [curved(w, 0.45, 2) for w in c.windows]
        self.mids = [w.mean(0) for w in self.side]
        self.fore, self.aft = self.whole(c.screen), self.whole(c.back)
        f, lo = self.body.grid()
        if c.bed:
            z0, z1, floor = c.bed
            x, y, z = (lo[i] + np.arange(f.shape[i]) * 0.018 for i in range(3))
            f = np.maximum(f, -np.maximum(np.maximum(np.abs(x)[:, None, None] - c.wide + 0.085, np.maximum(z0 - z, z - z1)[None, None]), (floor - y)[None, :, None])).astype(np.float32)
        self.solid = Field(f, lo, 0.018)

    def lights(self, far: bool) -> list[Array]:
        """The side windows; from afar with fewer places round their corners."""
        return self._far if far else self.side

    @staticmethod
    def whole(half: Line, step: float = 0.2) -> Array:
        """Both halves of something that lies across the middle."""
        return curved([*[(-p[0], *p[1:]) for p in half[::-1] if p[0] > 0], *[p for p in half if p[0] > 0]], step, 4)

    def flank(self, line: Array, off: float = 0.42) -> Fn:
        own = within(line)
        return lambda p: np.maximum(own(p[:, [2, 1]]), off - np.abs(p[:, 0]))

    def across(self, line: Array, sign: int) -> Fn:
        """Windscreen or rear window: what of the cabin looks forward or back."""
        own = within(line)
        # Only the glass itself, not a wall that happens to lie behind it.
        lo, hi = line[:, 1].min(), line[:, 1].max()
        mid = self.body.end(np.array([[0.0, lo], [0.0, hi]]), sign)
        at = lambda y: mid[0, 2] + (y - lo) / (hi - lo) * (mid[1, 2] - mid[0, 2])
        return lambda p: np.maximum(own(p[:, :2]), np.abs(sign * (at(p[:, 1]) - p[:, 2])) - 0.26)


LOOK = {"amber": ("plastic", rgb("#c8641a")), "red": ("plastic", rgb("#9a1414")), "white": ("plastic", rgb("#b9b6ae")), "grille": ("rubber", (0.4, 0.4, 0.4)), "slot": ("rubber", (0.35, 0.35, 0.35)),
        "head": ("glaze", (0.42, 0.44, 0.46))}


def grimed(c: Car, p: Array) -> Array:
    """How far a place lies below the line the road's dirt has reached, metres: over sills and lower doors, up in a fan behind each wheel, half way up the tail."""
    z = p[:, 2]
    lift = c.wheel - 0.315
    high = 0.43 + lift + 0.05 * np.sin(z * 4.1 + c.seed) + 0.03 * np.sin(z * 11.3)
    for az in c.axles:
        d = az - c.form.arch - z
        high = high + 0.36 * np.exp(-np.maximum(d + 0.05, 0) / 0.30) * ease(-0.30, -0.02, d)
    high = high + 0.24 * ease(-c.half + 0.16, -c.half + 0.02, z) - 0.10 * ease(c.half - 0.3, c.half - 0.05, z)
    return high - p[:, 1]


def wash(c: Car) -> Callable[[Array, Array, Array, list[str]], Array]:
    """Salt from the road, thick low down and in fans behind the wheels, and the car's own shade underneath. What it mirrors the page adds by itself."""
    salt, mud = np.array(rgb("#7f7b72", "car")), np.array(rgb("#55514a", "car"))

    def fn(p: Array, n: Array, tint: Array, tags: list[str]) -> Array:
        tag, up = np.array(tags), n[:, 1]
        out = tint.copy()
        body = np.isin(tag, ("", "body"))
        out *= (1 - 0.55 * ease(-0.12, -0.7, up))[:, None]
        a, b = p[:, 2] + 0.6 * np.abs(p[:, 0]), p[:, 1]
        creep = 0.6 * np.sin(a * 9.1 + 2.1 * np.sin(b * 7.3)) * np.cos(b * 8.7 + a * 2.2) + 0.4 * np.sin(a * 23.7 + b * 17.0)
        much = 0.88 * ease(0.0, 1.0, (grimed(c, p) + 0.16 + 0.07 * creep) / 0.34) + 0.07 * np.clip((c.belt + 0.1 - p[:, 1]) / 0.3, 0, 1)
        dirt = salt + (mud - salt) * np.clip(0.45 + 0.55 * creep + 0.8 * ease(0.42, 0.24, p[:, 1]), 0, 1)[:, None]
        dusty = body | np.isin(tag, ("wood", "low"))
        much = much * np.where(tag == "wood", 0.75, 1)
        out[dusty] = out[dusty] * (1 - much[dusty, None]) + dirt[dusty] * much[dusty, None]
        return out
    return fn


def metal(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """The plates with their openings and paint."""
    b = plan.plates[far]
    f = c.form
    r = f.arch
    b.arches(r)
    u, w = b.u, b.wall
    b.level(c.levels[:1] if far else c.levels)
    if not far:  # Rows for the dirt to fade over.
        b.level((0.40 + c.wheel - 0.315, 0.60 + c.wheel - 0.315), 0.0)
    if c.skirt:
        b.belt(c.skirt[0], "car", rgb(c.skirt[1], "car"), "body")
    if c.wood:
        line = w.side(curved(c.wood, 0.3))
        b.paint(line, "oak", (0.24, 0.205, 0.185), "wood")
    lo, hi, kind = c.bumper
    if kind not in ("body", "chrome"):
        for s in (1, -1):
            z = f.half - (f.proud[3] if f.proud else 0.45)
            q = np.array([(0.0, lo - 0.02), (0.0, hi + 0.003)])
            end = float(w.side(np.array([[z * s, 0.4]]))[0, 0])
            uu = u[(u < end) if s > 0 else (u > end)]
            uu = np.r_[uu, end] if s > 0 else np.r_[end, uu]
            uu = np.where(uu <= 0, -0.05, np.where(uu >= w.total - 1e-6, w.total + 0.05, uu))
            b.paint(np.vstack([np.stack([uu, np.full(len(uu), q[1, 1])], -1), np.stack([uu, np.full(len(uu), 0.0)], -1)[::-1]]), "plastic", rgb(kind), "low")
    if kind == "chrome" and not far:  # The dark between beam and body.
        for s in (1, -1):
            end = float(w.side(np.array([[s * (f.half - 0.21), 0.4]]))[0, 0])
            uu = u[(u < end) if s > 0 else (u > end)]
            uu = np.r_[-0.05, uu[1:], end] if s > 0 else np.r_[end, uu[:-1], w.total + 0.05]
            b.paint(np.vstack([np.stack([uu, np.full(len(uu), hi + 0.016)], -1), np.stack([uu, np.full(len(uu), lo - 0.012)], -1)[::-1]]), "rubber", (0.2, 0.2, 0.2), "dark")
    for line in plan.lights(far):
        b.window(line[::2] if far and len(line) > 14 else line)
    for line, sign in ((plan.fore, 1), (plan.aft, -1)):
        b.screen(line, sign)
    if c.sail:
        b.paint(b.high.side(curved(c.sail, 0.2)), "rubber", (0.55, 0.55, 0.58), "", "house")
    if c.pillars:
        lo_, hi_ = min(q[:, 1].min() for q in plan.side) - 0.004, max(q[:, 1].max() for q in plan.side) + 0.006
        a, d = c.pillars
        b.paint(b.high.side(np.array([(a, lo_), (d, lo_), (d, hi_), (a, hi_)])), "rubber", (0.55, 0.55, 0.58), "", "house")
    for many, sign in ((c.lamps, 1), (c.tails, -1)):
        for line, what in many:
            q = curved(line, 0.3, 2 if what == "chrome" else 4)
            if what == "chrome":
                q = np.where(q[:, :1] < 1e-3, np.array([-0.05, 0.0]), 0.0) + q
                b.paint(w.turn(q, sign), "chrome", CHROME, "chrome")
            elif far:
                q = curved(line, 0.4, 1)
                q = np.where(q[:, :1] < 1e-3, np.array([-0.05, 0.0]), 0.0) + q
                b.paint(w.turn(q, sign), LOOK[what][0], np.array(LOOK[what][1]) * (0.35 if what in ("grille", "slot") else 1), "lens")
            else:
                b.lamp(q, sign)
    if c.bed:
        z0, z1, _ = c.bed
        b.over.holes.append(np.array([(-0.03, z0), (c.wide - 0.085, z0), (c.wide - 0.085, z1), (-0.03, z1)]))
    if not far:
        for line in c.doors:
            b.shut(line)
        for line, where in c.lids:
            if where == "side":
                b.shut(line)
            elif where == "slit":  # The bed is bolted on behind the cab.
                b.shut(line, closed=False)
            elif where == "top":
                b.shut_top(line)
            elif where in ("back", "hatch"):
                b.shut_end(line, -1, house=where == "hatch")
            else:
                b.shut_turn(line, 1 if where == "nose" else -1)
        if c.rail:
            b.shut([(c.rail[1], c.rail[0]), (c.rail[2], c.rail[0])], closed=False)
    roof = ("cloth_plain", rgb(c.vinyl, "cloth_plain")) if c.vinyl else None
    b.emit(m, "car", rgb(c.color, "car"), wash(c), roof=roof, dull=lambda p: p[:, 1] - 0.40 - c.wheel + 0.315)


def shoulder(m: Fine, c: Car, plan: Plan) -> None:
    """Paint a centimetre behind the shoulder: the plates that meet there leave cracks between them, some millimetres wide at the foot of the windscreen's posts, through which one saw the lawn."""
    b, k = plan.body, 13
    z = np.linspace(c.half - 0.40, -c.half + 0.32, k)
    x = b.width(np.full(k, c.belt - 0.08), z) - 0.08
    top = b.trace(np.stack([x, np.full(k, c.belt + 0.5), z], -1), np.array([0.0, -1, 0]), 1.0, b.low)[:, 1] - 0.08
    rows = []
    for a in np.radians((-25, 15, 50, 90)):
        way = np.array([np.cos(a), np.sin(a), 0])
        p = b.trace(np.stack([x, top, z], -1) + way * 0.3, -way, 0.5, b.low)
        rows.append(p - way * 0.010)
    for s in (1, -1):
        sheet(m, np.array(rows) * (s, 1, 1), "car", cabin.shade(plain(c.color, "car"), 0.75), flip=s < 0)


# --- What finishes the openings
def seals(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """Rubber and chrome round every window, down to the glass and on through the thickness of the door."""
    b = plan.body
    for line, sign in [(w, 0) for w in plan.lights(far)] + [(plan.fore, 1), (plan.aft, -1)]:
        if far:
            line = line[::2]
        for mirrored in ((1, -1) if sign == 0 else (1,)):
            p = b.flank(line, fn=b.cab) if sign == 0 else b.end(line, sign, fn=b.cab)
            p, n = round_the(b, p)
            if mirrored < 0:
                p, n = (p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1]
            deep = DEEP[sign]
            if far:
                ribbon(m, p, n, [(0.012, 0.002), (-0.006, 0.003), (-0.006, -deep)], "chrome" if c.chrome_edge else "rubber", CHROME if c.chrome_edge else BLACK)
                continue
            if c.chrome_edge:
                ribbon(m, p, n, [(0.013, -0.001), (0.004, 0.006)], "chrome", CHROME)
                ribbon(m, p, n, [(0.004, 0.006), (-0.009, -0.013)], "rubber", BLACK)
            else:
                ribbon(m, p, n, [(0.008, 0.0005), (-0.009, -0.012)], "rubber", BLACK)
            ribbon(m, p, n, [(-0.009, -0.013), (0.002, -deep)], "plastic", cabin.shade(plain(c.hard), 0.6))


def drip(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """The gutter over the doors, from the foot of the windscreen along the roof's edge to the last post."""
    if not c.chrome_edge:
        return
    b = plan.plates[False]
    h = b.high
    v = np.linspace(h.fore + 0.02, h.aft - 0.02, 5 if far else 12)
    front = np.linspace(b.foot[0] + 0.03, float(np.interp(v[0], b.v, b.eave)) - 0.03, 3 if far else 5)
    q = np.vstack([np.stack([np.full(len(front), h.fore + 0.012), front], -1), np.stack([v, np.interp(v, b.v, b.eave) - 0.010], -1)])
    p = h.at(q)
    n = b.shell.normal(p, h.fn)
    for s in (1, -1):
        pp, nn = (p, n) if s > 0 else ((p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1])
        ribbon(m, pp, nn, [(0.007, 0.0), (0.003, 0.011), (-0.007, 0.0)], "chrome", CHROME, closed=False, flip=False)


def dome(plan: Plan, line: Array, sign: int, nu: int, nv: int, sink: float, bulge: float) -> Array:
    """A lens filling an outline, bulging in its middle."""
    r = plan.nose if sign > 0 else plan.tail
    q = fill(line, nu, nv)
    p = r.at(q)
    d = np.clip(-within(line)(q.reshape(-1, 2)).reshape(q.shape[:2]) / 0.03, 0, 1)
    return p + plan.body.normal(p, plan.body.low) * (bulge * (1 - (1 - d) ** 2) - sink)[..., None]


def cat_eyes(m: Fine, c: Car, plan: Plan, off: float) -> None:
    """The field within each rear lamp that throws somebody else's light back: a strip along the foot of its red part. off: how far it stands before the metal."""
    corners = next((line for line, what in c.tails if what == "red"), None)
    if corners is None:
        return
    line = curved(corners, 0.3, 2)
    (s0, y0), (s1, y1) = line.min(0), line.max(0)
    a, low = s0 + 0.13 * (s1 - s0), y0 + 0.14 * (y1 - y0)
    b = min(s1 - 0.13 * (s1 - s0), a + 0.19)
    high = low + min(0.032, 0.30 * (y1 - y0))
    p = plan.tail.at(np.array([[(s, y) for s in np.linspace(a, b, 2 if off > 0.01 else 4)] for y in (low, high)]))
    p = p + plan.body.normal(p, plan.body.low) * off
    n = np.cross(p[0, -1] - p[0, 0], p[-1, 0] - p[0, 0])
    for side in (1, -1):
        sheet(m, p * (side, 1, 1), "cat_eye", plain("#c01410"), flip=(n[2] > 0) != (side < 0))


def lamps(m: Fine, c: Car, plan: Plan) -> None:
    """Dark gap, rim, and behind it a dish with its bulb or a ribbed lens; grilles lie in a box of their own."""
    b = plan.body
    cat_eyes(m, c, plan, 0.0040)
    rng = np.random.default_rng(c.seed + 9)
    for many, sign in ((c.lamps, 1), (c.tails, -1)):
        r = plan.nose if sign > 0 else plan.tail
        for corners, what in many:
            if what == "chrome":
                continue
            line = curved(corners, 0.3, 4)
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
                    if c.chrome_edge and what == "grille":
                        ribbon(m, p, n, [(0.014, -0.002), (0.009, 0.012), (-0.004, 0.0)], "chrome", CHROME)
                    else:
                        ribbon(m, p, n, [(0.007, -0.001), (0.0, 0.002)], "rubber", BLACK)
                    ribbon(m, p, n, [(0.0, 0.002), (0.0, -0.07)], "rubber", (0.3, 0.3, 0.3, 0))
                    q = dome(plan, line, sign, 6, 2, 0.065, 0.0)
                    sheet(m, q, "rubber", (0.12, 0.12, 0.12, 0), flip=sign < 0)
                    continue
                if what == "head":
                    ribbon(m, p, n, [(0.008, 0.0008), (0.001, 0.0015)], "rubber", (0.25, 0.25, 0.25, 0))
                    ribbon(m, p, n, [(0.001, 0.002), (-0.006, 0.004), (-0.009, -0.009)], "chrome", CHROME)
                    # The dish: square at its mouth, round and deep at the bulb.
                    inner = p + (at - p) * 0.05
                    rows, tints = [], []
                    for u, d, tone in ((1.0, 0.008, 0.42), (0.80, 0.046, 0.60), (0.24, 0.074, 0.5)):
                        rows.append(at + (inner - at) * u - face * d)
                        tints.append(np.full(len(p), tone))
                    t = np.array(tints)
                    sheet(m, np.array(rows), "chrome", np.stack([t, t, t * 1.02, t * 0], -1).clip(0, 1), loop=True)
                    a = np.arange(6) * 2 * np.pi / 6
                    e1 = np.cross((0, 1.0, 0), face)
                    e1 /= np.linalg.norm(e1)
                    e2 = np.cross(face, e1)
                    disc = np.array([at - face * d + (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2) * q for q, d in ((0.024, 0.074), (0.020, 0.036), (0.0005, 0.032))])
                    sheet(m, disc, "glaze", plain("#cfc9b4", "glaze"), loop=True)
                    wide = np.ptp(np.linalg.norm((p - at)[:, [0, 2]], axis=1) * np.sign(p[:, 0] - at[0]))
                    # The glass is pressed in upright flutes: thin bright ridges are all that shows of it.
                    q = fill(line[:, ::-1], 1, max(5, round(wide / 0.04)))[1:-1]
                    for row in q:
                        e = turn(r.at(row[:, ::-1] + ((0, 0.006), (0, -0.006))))
                        w = np.array([0.0011, 0, 0])
                        k = e - face * 0.007
                        f = [(0, 1, 2, 3)] if sign > 0 else [(3, 2, 1, 0)]
                        put(m, np.array([k[0] - w, k[0] + w, k[1] + w, k[1] - w]), f, "chrome", (0.55, 0.55, 0.55, 0), smooth=False)
                    i = np.argsort(p[:, 1])[: max(3, len(p) // 3)]
                    i = i[np.argsort(p[i, 0])]
                    bank(m, p[i] - face * 0.012, np.tile(face, (len(i), 1)), 0.02 * np.sin(np.linspace(0.1, 3.0, len(i))) + 0.004, 0.022 * np.sin(np.linspace(0.1, 3.0, len(i))) * rng.uniform(0.7, 1.4) + 0.002, 2)
                    continue
                ribbon(m, p, n, [(0.0065, 0.001), (-0.0055, -0.010)], "rubber", (0.22, 0.22, 0.22, 0))
                # Pressed in ribs: fine ridges all across, the bulb's own reflector shining through brightest behind the middle.
                tall, wide = np.ptp(line[:, 1]), np.ptp(line[:, 0])
                nv = 2 * max(2, round(tall / 0.046))
                nu = max(2, round(wide / 0.13))
                q = dome(plan, line, sign, nu, nv, 0.006, 0.009)
                k = np.arange(nv + 1) % 2
                q = turn(q - plan.body.normal(q, plan.body.low) * (0.0028 * k)[:, None, None])
                mat, col = LOOK[what]
                x, y = np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1)
                tone = (0.55 + 0.75 * np.exp(-((x[None] / 0.55) ** 2 + (y[:, None] / 0.6) ** 2))) * np.where(k, 0.62, 1.12)[:, None]
                sheet(m, q, mat, np.concatenate([np.clip(np.array(col) * tone[..., None], 0, 1), np.zeros((nv + 1, nu + 1, 1))], -1), flip=(sign < 0) != (side < 0))


def bars(m: Fine, c: Car, plan: Plan, upright: Line = (), level: Line = (), mat: str = "chrome", tint: tuple[float, ...] = (0.42, 0.42, 0.42, 0), far: bool = False) -> None:
    """Grille: upright bars (s, from, to, width) and level ones (y, s from, s to, width), standing in their box."""
    for s, y0, y1, w in upright:
        for k in sorted({s, -s}):
            p = plan.nose.at(np.stack([np.full(2, k), np.linspace(y0, y1, 2)], -1)) + (0, 0, 0.010 if far else -0.004)
            a, d = np.array([w / 2, 0, 0]), np.array([0, 0, 0.03])
            sheet(m, np.array([p + a, p - a] if far else [p + a - d, p + a, p - a, p - a - d]), mat, tint, smooth=False)
    for y, s0, s1, w in level:
        k = 4 if far else 7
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
        s = np.concatenate([-np.linspace(long, 0.74, 4 if far else 8), np.linspace(-0.6, 0.6, 2 if far else 3), np.linspace(0.74, long, 4 if far else 8)])
        p = r.at(np.stack([s, np.full(len(s), mid)], -1))
        n = plan.body.normal(p, plan.body.low) * (1, 0, 1)
        for _ in range(3):  # Stiffer than the metal it follows.
            p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
            n[1:-1] = 0.25 * n[:-2] + 0.5 * n[1:-1] + 0.25 * n[2:]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        e = np.clip((long - np.abs(s)) / 0.1, 0, 1)[:, None] ** 0.5
        up = np.array([0.0, 1, 0])
        back = 0.055 * (0.35 + 0.65 * e)
        prof = [(-1, -0.03), (-0.97, 0.052), (-0.55, 0.080), (0.55, 0.080), (0.97, 0.048), (1, -0.03)] if far else [(-1, -0.03), (-0.97, 0.052), (-0.55, 0.080), (0.52, 0.080), (0.76, 0.074), (0.92, 0.058), (0.99, 0.036), (1, -0.03)]
        rows = np.array([p + up * h * a * (0.55 + 0.45 * e) + n * (back + (d - 0.03) * (0.4 + 0.6 * e)) for a, d in prof])
        tone = np.full(len(prof), 0.5)
        sheet(m, rows, "chrome", np.repeat(np.stack([tone, tone, tone, tone * 0], -1)[:, None], len(s), 1), flip=sign < 0)
        if not far:
            strip = np.array([p + up * v * (0.55 + 0.45 * e) + n * (back + (d - 0.03) * (0.4 + 0.6 * e)) for v, d in ((-0.024, 0.079), (-0.004, 0.094), (0.018, 0.079))])
            sheet(m, strip, "rubber", BLACK, flip=sign < 0)
            # What fell on it: a loaf along its whole back, run out at both ends, broken off where somebody's knee or a shovel went by.
            rng = np.random.default_rng(c.seed + 40 + sign)
            reach = long - 0.13
            gaps = np.sort(rng.uniform(-0.7, 0.7, 2)) * reach
            gaps = gaps if gaps[1] - gaps[0] > 0.45 else gaps[:1]
            ends = [-reach, *(g + d for g in gaps for d in (-rng.uniform(0.02, 0.05), rng.uniform(0.02, 0.05))), reach]
            ph = rng.uniform(0, 6, 3)
            for a, b in itertools.pairwise(ends):
                if b - a < 0.12 or any(a < g < b for g in gaps):
                    continue
                k = max(5, round((b - a) / 0.17))
                t = np.linspace(0, 1, k + 1)
                t = 0.15 * t + 0.85 * (0.5 - 0.5 * np.cos(np.pi * t))
                at = a + (b - a) * t
                on = lambda v, at=at, s=s: np.stack([np.interp(at, s, v[:, j]) for j in range(3)], -1)
                # Blunt where it broke, thinning out over a forearm's length toward the bumper's ends.
                near = [np.clip(v / (0.45 if q in (-reach, reach) else 0.07), 0, 1) for v, q in ((at - a, a), (b - at, b))]
                full, thin_ = np.sqrt(1 - (1 - near[0] * near[1]) ** 2), near[0] * near[1]
                lump = 0.86 + 0.16 * np.sin(at * 5 + ph[0]) + 0.10 * np.sin(at * 13 + ph[1])
                q, w, r_ = on(p), on(n), np.interp(at, s, 0.55 + 0.45 * e[:, 0])
                loaf(m, q + up * (h * 0.985 * r_)[:, None] + w * 0.040, w, 0.094 * full * (0.9 + 0.1 * lump), 0.050 * (0.35 * full + 0.65 * thin_) * np.where(full > 0, lump, 0))


def mouldings(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """Strips along the flank between the wheels, and the lips of their arches."""
    b, r = plan.body, c.form.arch
    if c.moulding:
        y, w, color = c.moulding
        mat, tint = ("chrome", (0.5, 0.5, 0.5, 0)) if color == "chrome" else ("plastic", plain(color))
        gaps = [d for line in c.doors for d in (min(q[0] for q in line), max(q[0] for q in line))]
        ends = [c.half - 0.32, c.axles[0] + r + 0.03, c.axles[0] - r - 0.03, c.axles[1] + r + 0.03, c.axles[1] - r - 0.03, -c.half + 0.30]
        for z1, z0 in zip(ends[::2], ends[1::2], strict=True):
            if z1 - z0 < 0.1:
                continue
            cuts = [z1, *sorted((g for g in set(gaps) if z0 + 0.05 < g < z1 - 0.05), reverse=True), z0]
            for a, d in itertools.pairwise(cuts):
                a, d = a - 0.006, d + 0.006
                z = np.r_[a, np.linspace(a - 0.012, d + 0.012, 2), d]
                p = b.flank(np.stack([z, np.full(len(z), y)], -1))
                n = b.normal(p)
                k = np.r_[0.35, np.ones(len(z) - 2), 0.35][:, None]
                up = np.array([0, 1.0, 0])
                rows = np.array([p + up * v * w / 2 * (0.6 + 0.4 * k) + n * q * k for v, q in ((-1.45, 0.0008), (-1.05, 0.002), (-0.8, 0.014), (0.8, 0.014), (1.1, -0.004))])
                for s in (1, -1):
                    sheet(m, rows[1:] * (s, 1, 1), mat, tint, flip=s < 0)
                    if not far:  # Its own shade and the dirt that holds under it.
                        sheet(m, rows[:2] * (s, 1, 1), "rubber", (0.35, 0.35, 0.35, 0), flip=s < 0)
    for az in c.axles:
        t = np.linspace(-0.16, np.pi + 0.16, 7 if far else 21)
        y = c.wheel + r * np.sin(np.clip(t, 0, np.pi)) - np.where((t < 0) | (t > np.pi), 0.075, 0)
        z = az - r * np.cos(np.clip(t, 0, np.pi))
        p = b.flank(np.stack([z, np.maximum(y, plan.plates[False].bottom + 0.01)], -1))
        n = b.normal(p)
        for s in (1, -1):
            pp, nn = (p, n) if s > 0 else ((p * (-1, 1, 1))[::-1], (n * (-1, 1, 1))[::-1])
            if c.chrome_edge:
                ribbon(m, pp, nn, [(0.011, -0.001), (0.004, 0.005), (-0.005, -0.035)], "metal", np.array([[(0.34, 0.34, 0.34, 0)] * len(t), [(0.30, 0.30, 0.30, 0)] * len(t), [(0.06, 0.06, 0.06, 0)] * len(t)]), closed=False)
            else:
                low = c.skirt is not None
                col = np.array(plain(c.skirt[1] if low else c.color, "car")) * (0.8, 0.8, 0.8, 1)
                ribbon(m, pp, nn, [(0.012, -0.0005), (0.0, 0.005), (-0.005, -0.035)], "paint", np.array([np.tile(col * k_ * (1, 1, 1, 0), (len(t), 1)) for k_ in (1.15, 0.9, 0.12)]).clip(0, 1), closed=False)


def wells(m: Fine, c: Car, plan: Plan, far: bool, rng: np.random.Generator) -> None:
    """The dark inside of each arch, slush frozen up into it, and the snow the tyre stands in."""
    b, r = plan.body, c.form.arch + 0.006
    for az in c.axles:
        t = np.linspace(-0.2, np.pi + 0.2, 9 if far else 19)
        z, y = az - r * np.cos(np.clip(t, 0, np.pi)), c.wheel + r * np.sin(np.clip(t, 0, np.pi)) - np.where((t < 0) | (t > np.pi), 0.11, 0)
        y = np.maximum(y, plan.plates[False].bottom + 0.012)
        x = b.flank(np.stack([z, y], -1))[:, 0] - 0.012
        rows = np.array([np.stack([np.full(len(z), v) if v < 0.7 else x, y, z], -1) for v in (0.9, 0.52)])
        wall = np.array([rows[1], np.stack([np.full(len(z), 0.52), np.full(len(z), y.min()), np.linspace(z[0], z[-1], len(z))], -1)])
        for s in (1, -1):
            for p in (rows, wall):
                sheet(m, p * (s, 1, 1), "rubber", (0.32, 0.32, 0.32, 0), flip=s < 0)
            if not far:
                # Most of what froze up in here has dropped off; a few crumbs are left, well in.
                for at_ in np.radians(rng.choice((22, 38, 118, 141, 158), 2, replace=False) + rng.uniform(-5, 5, 2)):
                    size = rng.uniform(0.018, 0.032)
                    v = r - 0.35 * size
                    heap(m, (s * (c.wide - 0.15 - rng.uniform(0, 0.08)), c.wheel + v * np.sin(at_) - size * 0.8, az - v * np.cos(at_)), size * 1.6, size * 1.3, size * 1.2, int(at_ * 100), 6, 2)
            # Pushed up round the tyre: a low bank, highest where it rolled to a stop, running out into the rest.
            n, rings = (8, (0.0, 1.0)) if far else (15, (0.0, 0.34, 0.68, 1.0))
            a = np.arange(n) / n * 2 * np.pi
            wob = 1 + 0.12 * np.sin(2 * a + rng.uniform(0, 6)) + 0.07 * np.sin(3 * a + rng.uniform(0, 6))
            turn_ = rng.uniform(0, 6)
            ring = []
            for u in rings:
                rz, rx = 0.13 + 0.36 * u * wob, 0.080 + 0.30 * u * wob
                up = 0.046 + 0.058 * np.sin(a) ** 2 * (1 + 0.35 * np.sin(a)) + 0.010 * np.sin(4 * a + turn_)
                # Its edge lies a hand's breadth under the ground's own snow: nowhere does it show.
                deep_ = 0.035 * u**3 if far else 0.115 * u**2.2
                ring.append(np.stack([s * (c.wide - 0.125) + rx * np.cos(a), up * (1 - u) ** 1.7 + (0.010 if far else 0.005) * np.sin((5 if far else 3) * a + turn_ + 4 * u) * u * (1 - u) * 4 - deep_, az - rz * np.sin(a)], -1))
            sheet(m, np.array(ring)[::-1], "snow", (0.44, 0.44, 0.5, 0.0), loop=True)


# --- What stands out from the body
def mirrors(m: Fine, c: Car, plan: Plan, far: bool, sides: tuple[int, ...] = (1, -1)) -> None:
    """A foot on the door, an arm, a shell with the glass set back in it, and snow on top."""
    z, y, shell = c.mirror
    b = plan.body
    p0 = b.flank(np.array([[z, y]]))[0]
    chrome = shell == "chrome"
    mat, tint = ("chrome", (0.5, 0.5, 0.5, 0)) if chrome else ("car", plain(c.color, "car")) if shell == "body" else ("plastic", plain(shell))
    wide, tall = (0.088, 0.062) if not c.bed else (0.095, 0.088)
    at = p0 + (0.125 if not c.bed else 0.155, 0.038 if not c.bed else 0.05, -0.02)
    q = lambda v, e: np.sign(v) * np.abs(v) ** e
    k = 7 if far else 18
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    for s in sides:
        turn = lambda v, s=s: np.asarray(v) * (s, 1, 1)
        # The arm: broad where it stands on the door, on under the shell.
        n = b.normal(p0[None])[0]
        axis = [p0 - n * 0.02, p0 + (0.030, 0.008, -0.003), at + (-0.045, -0.012, 0.0)]
        rows = []
        for o, ry, rz in zip(axis, (0.040, 0.030, 0.026), (0.062, 0.048, 0.03)):
            e = np.linspace(0, 2 * np.pi, 5 if far else 8, endpoint=False)
            rows.append(np.stack([np.full(len(e), o[0]), o[1] + ry * q(np.sin(e), 0.8), o[2] - rz * q(np.cos(e), 0.8)], -1))
        sheet(m, turn(rows), "plastic" if not chrome else mat, plain("#1a1a1c") if not chrome else tint, loop=True, flip=s < 0)
        # The shell, drawn out toward the nose.
        rows = []
        steps = ((0.088, 0.002), (0.085, 0.34), (0.074, 0.62), (0.055, 0.81), (0.026, 0.94), (-0.032, 1.0), (-0.047, 0.97), (-0.050, 0.93), (-0.042, 0.88))
        for dz, r in ((0.078, 0.55), (0.015, 0.96), (-0.045, 0.99), (-0.042, 0.88)) if far else steps:
            rows.append(np.stack([at[0] - 0.012 * (1 - r) + wide * r * q(np.cos(a), 0.55), at[1] + tall * r * q(np.sin(a), 0.6), np.full(k, at[2] + dz) - 0.10 * (at[0] + wide * r * q(np.cos(a), 0.55) - p0[0]) + 0.012], -1))
        rows = np.array(rows)
        sheet(m, turn(rows), mat, tint, loop=True, flip=s > 0)
        glass = rows[-1]
        put(m, turn(np.vstack([glass.mean(0)[None], glass])), [((0, i + 1, (i + 1) % k + 1) if s < 0 else (0, (i + 1) % k + 1, i + 1)) for i in range(k)], "car", np.vstack([(0.10, 0.12, 0.18, 0), np.where((glass[:, 1] < at[1])[:, None], (0.42, 0.42, 0.44, 0), (0.05, 0.07, 0.12, 0))]), smooth=False)
        snow_top = turn(at) + (0, tall * 0.86, 0.018)
        if far:
            heap(m, snow_top, wide * 0.88, 0.048, 0.046 + 0.010 * s, c.seed + 60 + s, 8, 2, 0.06)
        else:
            pat(m, snow_top + (0, 0.003, 0), wide * 0.90, 0.052, 0.040 + 0.008 * s, c.seed + 60 + s, 15, tall * 0.26)


def wipers(m: Fine, c: Car, plan: Plan) -> None:
    """Two arms from the well under the glass, blades lying on it, or stood up off it for the night."""
    foot = plan.fore[:, 1].min()
    metal, black = ("rubber", (0.55, 0.55, 0.55, 0)), ("rubber", (0.3, 0.3, 0.3, 0))
    b = plan.body
    for x, long in ((0.50, 0.52), (-0.10, 0.52)):
        on = lambda px, py: b.end(np.array([[px, py]]), 1)[0]
        pivot = on(x, foot - 0.008) + (0, 0.012, 0.01)
        rod(m, [pivot - (0, 0.03, 0), pivot + (0, 0.014, 0.0)], [0.016, 0.012], metal[0], 8, metal[1])
        if c.lifted:
            n = b.normal(on(x, foot + 0.1)[None])[0]
            # The arm stands up from its spring; the blade, hung in its middle, lies along it and has tipped back toward the glass.
            t = np.cross(n, (1.0, 0, 0))
            t *= np.sign(t[1])
            way = 0.62 * t + 0.78 * n + (-0.16, 0, 0)
            way /= np.linalg.norm(way)
            tip = pivot + way * 0.43
            rod(m, [pivot, pivot + way * 0.07, tip], [0.010, 0.008, 0.005], metal[0], 5, metal[1])
            d = 0.93 * t + 0.36 * n + (-0.16, 0, 0)
            d *= 0.25 / np.linalg.norm(d)
            o = tip - n * 0.016
            rod(m, [o - d, o + n * 0.010, o + d], [0.005, 0.007, 0.005], black[0], 4, black[1])
            rod(m, [o - d * 0.55 + n * 0.004, tip, o + d * 0.55 + n * 0.004], 0.0045, metal[0], 4, metal[1])
            bank(m, np.array([o + d * k + (0, 0.004, 0) for k in (0.2, 0.55, 0.9)]), np.tile((0.0, 0, 1), (3, 1)), 0.010, 0.012, 2)
            continue
        p = []
        for u in np.linspace(0.02, 1, 5):
            g = on(x - u * long, foot + 0.022 + 0.055 * u)
            p.append(g + b.normal(g[None])[0] * 0.010)
        p = np.array(p)
        rod(m, [pivot, (pivot + p[2]) / 2 + (0, 0.02, 0.022), p[2] + (0, 0.010, 0.010)], [0.009, 0.007, 0.005], metal[0], 4, metal[1])
        rod(m, p, 0.0055, black[0], 4, black[1])
        rod(m, [p[1] + (0, 0.008, 0.007), p[2] + (0, 0.014, 0.012), p[4] + (0, 0.008, 0.007)], 0.0035, metal[0], 4, metal[1])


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
                q = b.flank(curved([(z + 0.105, y - 0.030, 0.02), (z + 0.105, y + 0.022, 0.02), (z - 0.092, y + 0.022, 0.02), (z - 0.092, y - 0.030, 0.02)], 0.3, 1))
                q, nn = round_the(b, q)
                q, nn = (q, nn) if s > 0 else ((q * (-1, 1, 1))[::-1], (nn * (-1, 1, 1))[::-1])
                put(m, np.vstack([(q.mean(0) + nn.mean(0) * 0.0025)[None], q + nn * 0.0015]), [(0, i + 1, (i + 1) % len(q) + 1) for i in range(len(q))], "rubber", (0.25, 0.25, 0.25, 0))
                rod(m, t([p[0] - n[0] * 0.006, p[0] + n[0] * 0.020 - (0, 0, 0.012), p[2] + n[2] * 0.020 + (0, 0, 0.012), p[2] - n[2] * 0.006]), [0.012, 0.0095, 0.0095, 0.012], "chrome", 8, CHROME, caps=False)
                rod(m, t([p[3] - n[3] * 0.004, p[3] + n[3] * 0.012]), 0.013, "chrome", 7, (0.34, 0.34, 0.34, 0))
            else:
                # A flap over a dark hollow.
                q = b.flank(curved([(z + 0.10, y - 0.026, 0.02), (z + 0.10, y + 0.026, 0.02), (z - 0.10, y + 0.026, 0.02), (z - 0.10, y - 0.026, 0.02)], 0.3, 1))
                q, nn = round_the(b, q)
                q, nn = (q, nn) if s > 0 else ((q * (-1, 1, 1))[::-1], (nn * (-1, 1, 1))[::-1])
                ribbon(m, q, nn, [(0.004, -0.001), (0.0, 0.003)], "rubber", BLACK)
                mid = q.mean(0) + nn.mean(0) * 0.003
                put(m, np.vstack([mid[None], q + nn * 0.003]), [(0, i + 1, (i + 1) % len(q) + 1) for i in range(len(q))], "rubber", (0.35, 0.35, 0.35, 0))
                e = np.array([p[0] + (0, 0.010, 0.012), p[1] + (0, 0.010, 0), p[2] + (0, 0.010, -0.012)])
                up = np.array([0, 1.0, 0])
                rows = np.array([e + up * v + n[:3] * d for v, d in ((-0.018, 0.012), (-0.016, 0.019), (0.012, 0.019), (0.016, 0.004))])
                sheet(m, t(rows), "car", plain(c.color, "car"), flip=s < 0)
                rod(m, t([p[3] + (0, -0.012, 0.012), p[3] + (0, -0.012, 0.012) + n[3] * 0.006]), 0.009, "chrome", 6, (0.3, 0.3, 0.3, 0))
            lump = b.flank(np.stack([np.linspace(z + 0.07, z - 0.07, 5), np.full(5, y + (0.007 if mat == "chrome" else 0.024))], -1))
            w = np.sin(np.linspace(0.15, 3.0, 5))
            bank(m, t(lump + n[0] * 0.004), np.tile(t(n[0] * (1, 0, 1)), (5, 1)), 0.014 * w + 0.002, 0.009 * w + 0.001, 2)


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
        m.tube([(x, z + 0.012, y + 0.056), (x, z + 0.018, y + 0.056)], 0.007, "chrome", 5)
    m.bevel_box((-0.05, z - 0.004, y + 0.098), (0.05, z + 0.022, y + 0.115), 0.004, "rubber", BLACK)
    bank(m, np.array([[x, y + 0.084, -z - 0.010] for x in np.linspace(-0.155, 0.155, 6)]), np.tile((0.0, 0, -1), (6, 1)), 0.016, 0.02 + 0.014 * np.sin(np.linspace(0, 7, 6)), 2)


def aerial(m: Fine, x: float, z: float, y: float, long: float = 0.75, far: bool = False) -> None:
    if far:
        rod(m, [(x, y, z), (x * 1.03, y + long, z - 0.09)], 0.003, "chrome", 3, caps=False)
        return
    rod(m, [(x, y - 0.02, z), (x, y + 0.03, z)], [0.016, 0.010], "chrome", 8)
    rod(m, [(x, y, z), (x * 1.01, y + long * 0.5, z - 0.03), (x * 1.03, y + long, z - 0.09)], [0.0035, 0.0025, 0.0018], "chrome", 4)
    pillow(m, (x * 1.03, y + long, z - 0.09), (0.006, 0.006, 0.006), "chrome", CHROME, 1.0, nu=6, nv=4)


def exhaust(m: Fine, c: Car, x: float, y: float = 0.31) -> None:
    """Its end shows under the bumper and no further, black within, a beard of ice on its lip."""
    z = -c.half + c.form.bow[1] * (abs(x) / c.wide) ** 2.4 + 0.06
    rod(m, [(x, y + 0.02, z + 0.7), (x, y, z)], 0.022, "metal", 12, (0.16, 0.14, 0.12, 0), caps=False)
    rod(m, [(x, y, z), (x, y + 0.002, z + 0.08)], 0.019, "rubber", 8, (0.08, 0.08, 0.08, 0), caps=False)
    pillow(m, (x - 0.02, y + 0.03, z + 0.75), (0.13, 0.06, 0.28), "metal", (0.12, 0.11, 0.10, 0), 0.6, nu=9, nv=4)


def hints(m: Fine, c: Car, plan: Plan) -> None:
    """The far version's gaps, handles, plate and lamps, as flat strips a finger's breadth off the metal: through the zoom they are still seen."""
    b = plan.body
    cat_eyes(m, c, plan, 0.012)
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
        rim(m, line, on, reach, 0.18 if far else 0.21, far, seed)
    for i, line in enumerate(plan.lights(far)):
        for s in (1, -1):
            upright(line, lambda q, s=s: b.flank(q, 0.016) * (s, 1, 1), c.seed + i * 2.3 + (s > 0) * 5.1)
    for line, sign in ((plan.fore, 1), (plan.aft, -1)):
        if b.normal(b.end(line.mean(0)[None], sign))[0, 1] < 0.42:
            upright(line, lambda q, sign=sign: b.end(q, sign, 0.016), c.seed + 31.0)
            continue
        q = fill(line, 8 if far else 11, 4 if far else 6)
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
        z = np.linspace(back + 0.03, front - 0.03, 6)
        for s in (1, -1):
            t = np.linspace(0, 1, 6)
            t = t if rng.uniform() < 0.6 else 1 - t
            lump = np.exp(-3.2 * t) + 0.18 + 0.12 * np.sin(z * 17 + rng.uniform(0, 6))
            lump = np.clip(lump, 0.05, 1.1) * np.minimum(1, np.minimum(np.arange(6), np.arange(6)[::-1]) / 2 + 0.1)
            p = b.flank(np.stack([z, np.full(6, lo + 0.006)], -1), 0.012) * (s, 1, 1)
            bank(m, p, np.tile((s, 0.0, 0), (6, 1)), 0.012 + 0.022 * lump, rng.uniform(0.05, 0.10) * lump + 0.004, 2)


def snow(c: Car, plan: Plan) -> tuple[Field, Callable[[Array], Array]]:
    """The load on it, and whether a place on glass lies under it."""
    b = plan.body
    screen, rear = plan.fore, plan.aft
    top_f, foot_f, top_r, foot_r = screen[:, 1].max(), screen[:, 1].min(), rear[:, 1].max(), rear[:, 1].min()
    ph = np.random.default_rng(c.seed).uniform(0, 6.28, 12)
    clear = fans(c, plan)
    roof_front, roof_back = b.end(np.array([[0, top_f]]), 1)[0, 2], b.end(np.array([[0, top_r]]), -1)[0, 2]
    foot_front, foot_back = b.end(np.array([[0, foot_f]]), 1)[0, 2], b.end(np.array([[0, foot_r]]), -1)[0, 2]
    line_ = lambda x: c.slid * (1 + 0.16 * np.sin(x * 2.6 + ph[0]) + 0.07 * np.sin(x * 7.1 + ph[1]) + 0.04 * np.sin(x * 17 + ph[4])) + 0.1 * x * np.sin(ph[2])
    own_f, own_r = within(screen), within(rear)
    wind = 1.0 if ph[7] > 3.14 else -1.0

    def much(x: Array, y: Array, z: Array) -> Array:
        """How much of a full load lies at a place on the metal."""
        # Blown thinner toward the side the wind came from, and in long low waves.
        out = 0.90 - 0.13 * wind * x / c.wide + 0.10 * np.sin(z * 1.9 + ph[3] + 0.9 * np.sin(x * 2.1 + ph[8])) + 0.06 * np.sin(x * 3.7 + z * 2.3 + ph[9])
        bonnet = z > foot_front
        # On the bonnet it is thinner, and runs out toward the nose, where the wind of the drive or the slope took it.
        far = c.half - z + 0.05 * np.sin(x * 5.0 + ph[5]) + 0.03 * np.sin(x * 13.0 + ph[6])
        out = np.where(bonnet, out * (0.30 + 0.62 * ease(0.02, 0.62, far)), out)
        if c.warm:
            # The engine has run tonight: bare, wet metal over it, slush round that, and what is left along the wings and under the glass.
            mid = (foot_front + c.half) / 2 + 0.02
            e = np.hypot(x / (0.30 + 0.30 * c.warm), (z - mid) / (0.22 + 0.24 * c.warm)) + 0.13 * np.sin(np.arctan2(z - mid, x) * 3 + ph[10]) + 0.08 * np.sin(np.arctan2(z - mid, x) * 7 + ph[11]) + 0.05 * np.sin(x * 23 + 3 * np.sin(z * 17))
            out = np.where(bonnet, out * ease(0.93, 1.75, e) ** 0.8 * ease(0.90, 1.0, e), out)
        t = (roof_front - z) / (roof_front - foot_front)
        fore = (t > 0.0) & (t < 1.0) & (y > foot_f - 0.02)
        q = np.stack([x.ravel(), y.ravel()], -1)
        if c.wiped:
            f = clear(q).reshape(x.shape)
            glassy = np.where((f < 0.016) | (t < 0.84 + 0.05 * np.sin(x * 9 + ph[5])), 0.0, 0.42)
        else:
            glassy = np.where(t < line_(x), 0.0, 0.42 + 0.6 * np.clip((t - line_(x)) / 0.45, 0, 1))
        # A post is too steep and narrow to hold any.
        glassy = np.where(own_f(q).reshape(x.shape) > 0.035, np.where(c.wiped, 0.0, glassy * 0.8), glassy)
        # What slid down the glass has piled up at its foot, round the wipers.
        lee = (0.42 + 0.14 * np.sin(x * 4.3 + ph[1])) * np.exp(-(((t - 1.07) / 0.16) ** 2)) * (z > c.middle) * (0.55 if c.wiped else 1)
        u = (z - roof_back) / (foot_back - roof_back + 1e-6)
        aft = (u > 0.0) & (u < 1.0) & (y > foot_r - 0.02) & (abs(foot_back - roof_back) > 0.15)
        glass_r = own_r(q).reshape(x.shape) < 0.05
        held = 0.55 + 0.5 * np.clip(u, 0, 1) if not c.swept else np.where(glass_r & (np.abs(x) < c.swept + 0.06), np.where(u > 0.86 + 0.05 * np.sin(x * 11), 0.8, 0.0), 0.6)
        out = np.where(fore, glassy, np.where(aft, held, out + lee))
        for bx, bz, wx, wz in c.brushed:
            e = np.hypot((x - bx) / wx, (z - bz) / wz) + 0.10 * np.sin(np.arctan2(z - bz, x - bx) * 5 + ph[6])
            out = out * ease(0.88, 1.22, e)
        if c.bed:  # The rails are too narrow for it here; `bed` lays theirs.
            out = np.where((z < c.bed[1] + 0.13) & ((np.abs(x) > c.wide - 0.12) | (z > c.bed[1] - 0.02)) & (y < c.belt + 0.1), 0.0, out)
        return np.clip(out, 0, 1.25)

    lowest = 0.60
    white = load(plan.solid, c.snow, lambda x, z, y: much(x, y, z), seed=c.seed, floor=lowest)
    return white, lambda p: white.at(p + b.normal(p) * 0.022) < 0


# --- One car
def finish(a: Asset, c: Car, extra: Callable[[Fine, bool, Plan], None] | None = None, load_: tuple[int, int] = (1650, 520)) -> Asset:
    plan = Plan(c)
    b, f = plan.body, plan.solid
    white, covered = snow(c, plan)
    rooms = {far: Room(c, plan, far) for far in (False, True)}

    def draw(m: Fine, far: bool) -> None:
        last, told = 0, []

        def note(what: str) -> None:
            nonlocal last
            told.append(f"{what} {m.triangles - last}")
            last = m.triangles
        metal(m, c, plan, far)
        note("metal")
        room, start = rooms[far], len(m.faces)
        if not far:
            shoulder(m, c, plan)
        room.draw(m)
        held = ((start, len(m.faces)),)
        note("lining")
        seals(m, c, plan, far)
        drip(m, c, plan, far)
        note("seals")
        mouldings(m, c, plan, far)
        bumpers(m, c, plan, far)
        note("trim")
        rng = np.random.default_rng(c.seed + 5)
        wells(m, c, plan, far, rng)
        note("wells")
        for az in c.axles:
            for s in (1, -1):
                wheel(m, c.wheel, c.hub, (s * (c.wide - 0.125), az), far, rng, c.hub_color)
        note("wheels")
        mirrors(m, c, plan, far)
        note("mirrors")
        z0 = cabin.dash(m, c, far, room)
        cabin.wheel(m, c, z0, far)
        note("dash")
        if c.seats:
            c.seats(m, c, far)
        note("seats")
        hook = cabin.mirror(m, c, b.end(np.array([[0.0, plan.fore[:, 1].max() - 0.02]]), 1, 0.03)[0], far)
        if c.things:
            c.things(m, c, b, far, hook)
        note("things")
        rime(m, c, plan, far, covered)
        note("rime")
        def drop(p: Array) -> Array:
            """Snow within the metal, and what of a pickup's load would hang down into its wheel wells."""
            out = f.at(p) + 0.6 * f.h
            return np.where(np.abs(p[:, 0]) > 0.51, np.minimum(out, np.hypot(p[:, 1] - c.wheel, p[:, 2] - c.axles[1]) - c.form.arch - 0.005), out) if c.bed else out
        lay(m, white, load_[1] if far else load_[0], "snow", drop=drop, far=far)
        note("snow")
        if not far:
            lamps(m, c, plan)
            note("lamps")
            wipers(m, c, plan)
            handles(m, c, plan)
            plate(m, c, plan)
            note("small")
            ledges(m, c, plan, rng)
            note("ledges")
            room.doors(m)
            cabin.lever(m, c, z0)
            if c.cards:
                room.belts(m, c.cards[0][0] - 0.05)
            note("doors")
        else:
            hints(m, c, plan)
            if c.lifted:
                wipers(m, c, plan)
        if extra:
            extra(m, far, plan)
        note("extra")
        polish(m)
        hidden = unseen(m, (c.wide, c.half), far, held=held)
        print("   ", "far " if far else "near", m.triangles, "after", hidden, "unseen;", ", ".join(told), flush=True)
    both(a, draw)
    a.pane = glazing(c, plan)
    half = c.half
    a.solid_poly([(-c.wide, -half + 0.12), (-c.wide + 0.2, -half), (c.wide - 0.2, -half), (c.wide, -half + 0.12), (c.wide, half), (-c.wide, half)], c.roof_y)
    return a


# --- The six
def van_seats(m: Fine, c: Car, far: bool) -> None:
    for s in (-1, 1):
        cabin.seat(m, c, s * 0.39, 0.80, 0.42, 0.25, far, flutes=0.0)
    cabin.seat(m, c, 0.12, 0.80, -0.62, 0.56, far, bench=2, flutes=0.0)
    cabin.seat(m, c, 0.0, 0.80, -1.50, 0.66, far, bench=3, high=0.30, flutes=0.0)


def van_things(m: Fine, c: Car, b: Shell, far: bool, hook: tuple[float, float, float]) -> None:
    """Four children under ten live in here."""
    cabin.child_seat(m, 0.36, 0.80, -0.60, far)
    pillow(m, (-0.18, 0.86, -0.56), (0.18, 0.06, 0.17), "cloth_plain", plain("#8a4a3a", "cloth_plain"), 0.5, nu=8 if far else 12, nv=3)
    if far:
        return
    y = c.belt - 0.012
    # Crumbs, a lost crayon, a mitten on the dash; a paper cup in front of the passenger.
    rng = np.random.default_rng(4)
    for _ in range(4):
        x, z, r = rng.uniform(-0.15, 0.7), c.fire - rng.uniform(0.06, 0.3), rng.uniform(0.003, 0.008)
        block(m, (x - r, y - 0.02, z - r), (x + r, y + r - 0.002, z + r), "paper", plain("#b98a4a", "paper"))
    rod(m, [(-0.3, y + 0.004, 1.24), (-0.22, y + 0.004, 1.27)], 0.005, "paper", 6, plain("#2f7d3a", "paper"))
    pillow(m, (-0.52, y + 0.018, 1.20), (0.05, 0.02, 0.075), "wool", plain("#c23a30", "wool"), 0.8, turn=30, nu=10, nv=4)
    pillow(m, (-0.475, y + 0.018, 1.165), (0.016, 0.014, 0.035), "wool", plain("#c23a30", "wool"), 0.9, turn=70, nu=7, nv=3)
    rod(m, [(0.02, y - 0.02, 1.18), (0.02, y + 0.10, 1.18)], [0.028, 0.038], "paper", 10, plain("#d9d4c6", "paper"))
    cabin.air_tree(m, (hook[0], hook[1] - 0.07, hook[2]), "#2f8a3c", 0.5)
    # Books on the last bench, a drawing stuck to the rear side window.
    cabin.book(m, (-0.30, 0.803, -1.42), (0.24, 0.012, 0.18), "#3a62a8", 20)
    cabin.book(m, (-0.28, 0.815, -1.41), (0.2, 0.01, 0.16), "#c8a030", -12)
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
    form = Form(half=2.36, wide=0.915, edge=0.05, end=0.11, eaves=0.07, crown=0.03, bow=(0.20, 0.05), lead=(0.20, 0.05), axles=(1.45, -1.42), arch=0.383, flare=0.009, cowl=1.45, tilt=0.012,
                low=[(-2.28, 0.21, 0.08), (2.12, 0.21, 0.08), (2.30, 0.31, 0.10), (2.36, 0.55, 0.14), (2.28, 0.765, 0.10), (1.98, 0.89, 0.6), (1.42, 1.02, 0.5), (1.2, 1.058, 0.3), (-2.33, 1.062, 0.03), (-2.36, 0.55, 0.2), (-2.34, 0.30, 0.10)],
                cabin=[(1.62, 0.95), (0.62, 1.60, 0.30), (0.28, 1.70, 0.6), (-1.88, 1.71, 0.5), (-2.21, 1.65, 0.07), (-2.318, 1.0), (-2.311, 0.95)],
                section=[(0.21, 0.065), (0.32, 0.018, 0.05), (0.56, 0.0, 0.1), (0.80, 0.0, 0.010), (1.06, 0.040)], side=[(1.0, 0.868), (1.35, 0.808, 0.3), (1.71, 0.705)],
                plan=[(0, 0), (1.5, 0.0, 0.5), (2.36, 0.045)], waist=[(-2.36, 0.070), (-1.70, 0.0, 0.5), (3, 0)], proud=(0.36, 0.575, 0.012, 0.52), dome=(0.42, 0.62, 0.010, 0.05))
    c = Car(form, "#6b1a20", wheel=0.325, belt=1.0, hub="cover", hub_color=(0.30, 0.30, 0.31, 0), slid=0.55, seed=3, wiped=True, warm=0.7, plate=0.80, levels=(0.785, 0.815),
            windows=[[(1.02, 1.085, 0.02), (1.02, 1.165, 0.03), (0.60, 1.475, 0.10), (0.22, 1.565, 0.05), (0.20, 1.085, 0.05)], [(0.10, 1.085, 0.05), (0.12, 1.575, 0.05), (-0.92, 1.585, 0.05), (-0.92, 1.085, 0.05)],
                     [(-1.02, 1.085, 0.05), (-1.02, 1.585, 0.05), (-1.95, 1.565, 0.07), (-2.06, 1.10, 0.06)]],
            sail=[(1.045, 1.06), (1.045, 1.17), (1.24, 1.06, 0.02)], pillars=(-1.0, 0.18),
            screen=[(0.76, 1.03, 0.07), (0.62, 1.555, 0.08)], back=[(0.70, 1.115, 0.08), (0.61, 1.555, 0.09)],
            lamps=[([(0.0, 0.615), (0.40, 0.615, 0.02), (0.39, 0.725, 0.02), (0, 0.735)], "grille"), ([(0.43, 0.612, 0.02), (0.725, 0.615, 0.015), (0.725, 0.735, 0.015), (0.43, 0.728, 0.03)], "head"),
                   ([(0.742, 0.615, 0.015), (0.98, 0.63, 0.04), (0.96, 0.735, 0.04), (0.742, 0.735, 0.015)], "amber"), ([(0, 0.27), (0.58, 0.27, 0.03), (0.58, 0.33, 0.03), (0, 0.33)], "slot")],
            tails=[([(0.755, 0.66, 0.02), (0.965, 0.66, 0.03), (0.965, 0.78, 0.004), (0.755, 0.78, 0.004)], "red"), ([(0.755, 0.79, 0.004), (0.965, 0.79, 0.004), (0.965, 0.84, 0.004), (0.76, 0.84, 0.004)], "white"), ([(0.762, 0.85, 0.004), (0.965, 0.85, 0.004), (0.955, 1.00, 0.03), (0.785, 1.00, 0.02)], "red")],
            doors=[[(1.25, 1.045, 0.02), (1.20, 0.7, 0.3), (1.05, 0.36, 0.2), (0.92, 0.27, 0.08), (0.155, 0.27, 0.05), (0.155, 1.615, 0.06), (0.36, 1.60, 0.2), (0.63, 1.51, 0.1)],
                   [(0.155, 0.27, 0.05), (0.155, 1.615, 0.06), (-0.97, 1.625, 0.05), (-0.97, 0.27, 0.05)]],
            rail=(0.945, -0.99, -2.10), lids=[([(0.0, 0.592), (0.735, 0.592, 0.05), (0.735, 1.05)], "back"), ([(0.755, 1.05), (0.66, 1.63, 0.06), (0.0, 1.645)], "hatch"),
                  ([(-1.70, 0.79, 0.03), (-1.70, 0.92, 0.03), (-1.85, 0.92, 0.03), (-1.85, 0.79, 0.03)], "side"), ([(0.815, 1.56), (0.79, 1.95, 0.2), (0.70, 2.19, 0.1), (0.28, 2.245, 0.3), (0.0, 2.25)], "top"), ([(0.0, 0.59), (0.90, 0.59), (1.10, 0.59)], "nose")],
            bumper=(0.36, 0.575, "#4d4e53"), moulding=(0.555, 0.06, "#48494d"), skirt=(0.50, "#54565b"), handles=([(0.30, 0.90), (0.02, 0.90)], "body"), mirror=(1.10, 1.10, "body"),
            fire=1.36, dash=0.52, floor=0.42, driver=0.39, cloth="#887e82", hard="#706b6d", roofing="#aba69e", cards=[(0.2, 1.05, "crank")], seats=van_seats, things=van_things, swept=0.42, brushed=[(0.74, 0.75, 0.2, 0.5)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, level=[(0.645, -0.39, 0.39, 0.012), (0.672, -0.39, 0.39, 0.012), (0.699, -0.38, 0.38, 0.012)], mat="plastic", tint=plain("#3b3c40"), far=far)
        aerial(m, 0.76, 1.42, 1.0, far=far)
        # Roof rails, the ends showing out of the snow.
        for s in (-1, 1):
            p = plan.body.march(np.array([[s * 0.56, 1.9, z] for z in (0.05, -1.80)]), np.tile((0.0, -1, 0), (2, 1)), 0.6)
            q = np.linspace(p[0], p[1], 5)
            rod(m, [p[0], p[0] + (0, 0.045, -0.05), *(q[1:-1] + (0, 0.05, 0)), p[1] + (0, 0.045, 0.05), p[1]], 0.012, "rubber", 4 if far else 6)
        if far:
            return
        exhaust(m, c, -0.45, 0.265)
        # A bumper sticker, no word to be read.
        p = plan.tail.at(np.array([[-0.62, 0.42], [-0.34, 0.42], [-0.34, 0.50], [-0.62, 0.50]])) - (0, 0, 0.004)
        put(m, p, [(3, 2, 1, 0)], "paper", plain("#c9b23c", "paper"), smooth=False)
        p = plan.tail.at(np.array([[-0.60, 0.445], [-0.36, 0.445], [-0.36, 0.475], [-0.60, 0.475]])) - (0, 0, 0.0055)
        put(m, p, [(3, 2, 1, 0)], "paper", plain("#34406e", "paper"), smooth=False)
    return finish(Asset("van"), c, extra, load_=(930, 480))


def bench_seats(m: Fine, c: Car, far: bool) -> None:
    hip = c.floor + 0.27
    for s in (-1, 1):
        cabin.seat(m, c, s * 0.37, hip, 0.02, 0.29, far, high=0.30)
    cabin.seat(m, c, 0.0, hip, -0.86, 0.68, far, bench=2, rest=0.0, high=0.30, flutes=0.15)


def wagon_things(m: Fine, c: Car, b: Shell, far: bool, hook: tuple[float, float, float]) -> None:
    """A nurse on nights, a man who mends everything, a girl who films."""
    # In the load space: a toolbox, a coil of cord, a blanket, a present that is not to be found.
    block(m, (-0.50, 0.62, -1.62), (-0.06, 0.80, -1.42), "paint", plain("#a02a22", "paint"), r=0.0 if far else 0.008)
    pillow(m, (0.38, 0.72, -1.55), (0.30, 0.10, 0.22), "wool", plain("#5c6b4a", "wool"), 0.6, nu=8 if far else 14, nv=4)
    cabin.present(m, (0.02, 0.62, -1.86), (0.42, 0.24, 0.26), "#2c6b4a", "#c8382e", 14, far)
    if far:
        return
    block(m, (-0.42, 0.80, -1.53), (-0.14, 0.825, -1.51), "chrome", CHROME, r=0.004)
    for k in range(2):
        a = np.linspace(0, 2 * np.pi, 9)
        rod(m, np.stack([-0.40 + (0.13 + 0.006 * k) * np.cos(a), np.full(9, 0.635 + 0.017 * k), -1.90 + (0.13 + 0.004 * k) * np.sin(a)], -1), 0.0095, "rubber", 3, plain("#c86a1c", "rubber"), caps=False)
    cabin.lanyard(m, (hook[0], hook[1], hook[2]))
    y = c.belt - 0.012
    cabin.cassette(m, (-0.26, y + 0.004, 0.80), 24)
    # Her cup, his folded map, a roll of tape for the lights.
    rod(m, [(-0.05, y - 0.012, 0.82), (-0.05, y + 0.12, 0.82), (-0.05, y + 0.145, 0.82)], [0.035, 0.037, 0.030], "metal", 7, (0.32, 0.36, 0.42, 0))
    block(m, (-0.62, y + 0.0, 0.72), (-0.42, y + 0.012, 0.84), "paper", plain("#cfc9a8", "paper"))
    block(m, (-0.61, y + 0.012, 0.74), (-0.50, y + 0.014, 0.83), "paper", plain("#7d9a86", "paper"))


def wagon() -> Asset:
    form = Form(half=2.44, wide=0.895, edge=0.024, end=0.055, eaves=0.045, crown=0.016, bow=(0.05, 0.03), lead=(0.09, 0.03), axles=(1.52, -1.27), arch=0.378, cowl=1.17, tilt=0.012,
                low=[(-2.36, 0.24, 0.06), (2.24, 0.24, 0.06), (2.39, 0.35, 0.08), (2.435, 0.60, 0.1), (2.41, 0.828, 0.026), (1.13, 0.945, 0.7), (0.9, 0.95, 0.2), (-2.40, 0.96, 0.03), (-2.44, 0.62, 0.2), (-2.41, 0.35, 0.08)],
                cabin=[(1.18, 0.88), (0.52, 1.368, 0.09), (0.30, 1.43, 0.6), (-2.05, 1.45, 0.5), (-2.25, 1.405, 0.05), (-2.425, 0.93), (-2.42, 0.88)],
                section=[(0.24, 0.05), (0.33, 0.016, 0.03), (0.52, 0.003, 0.1), (0.872, 0.0, 0.005), (0.96, 0.016)], side=[(0.90, 0.866), (1.2, 0.788, 0.2), (1.45, 0.682)],
                plan=[(0, 0), (1.6, 0.0, 0.5), (2.44, 0.018)], dome=(0.34, 0.50, 0.009, 0.018))
    c = Car(form, "#2b3d55", wheel=0.32, belt=0.925, hub="flute", hub_color=(0.27, 0.27, 0.275, 0), slid=0.3, seed=9, frost=0.8, plate=0.72, lifted=True, levels=(0.864, 0.880),
            windows=[[(0.79, 0.985, 0.03), (0.43, 1.295, 0.07), (0.13, 1.345, 0.035), (0.11, 0.985, 0.03)], [(0.03, 0.985, 0.03), (0.03, 1.352, 0.035), (-0.78, 1.357, 0.035), (-0.86, 0.985, 0.03)], [(-0.95, 0.985, 0.03), (-0.88, 1.357, 0.035), (-1.99, 1.352, 0.05), (-2.16, 0.995, 0.05)]],
            screen=[(0.775, 0.965, 0.05), (0.635, 1.322, 0.05)], back=[(0.74, 1.0, 0.05), (0.62, 1.335, 0.06)],
            lamps=[([(0.0, 0.575), (0.41, 0.575, 0.006), (0.41, 0.785, 0.006), (0, 0.79)], "grille"), ([(0.425, 0.56, 0.01), (0.865, 0.56, 0.02), (0.865, 0.797, 0.02), (0.425, 0.797, 0.01)], "chrome"),
                   ([(0.445, 0.655, 0.012), (0.625, 0.655, 0.012), (0.625, 0.782, 0.012), (0.445, 0.782, 0.012)], "head"), ([(0.645, 0.655, 0.012), (0.82, 0.655, 0.012), (0.82, 0.782, 0.012), (0.645, 0.782, 0.012)], "head"),
                   ([(0.445, 0.578, 0.008), (0.82, 0.578, 0.008), (0.82, 0.638, 0.008), (0.445, 0.638, 0.008)], "amber"), ([(0.885, 0.60, 0.008), (1.03, 0.60, 0.008), (1.03, 0.775, 0.008), (0.885, 0.775, 0.008)], "amber")],
            tails=[([(0.735, 0.60, 0.012), (0.90, 0.60, 0.012), (0.90, 0.925, 0.012), (0.735, 0.925, 0.012)], "chrome"), ([(0.75, 0.71, 0.008), (0.885, 0.71, 0.008), (0.885, 0.91, 0.008), (0.75, 0.91, 0.008)], "red"), ([(0.75, 0.62, 0.008), (0.885, 0.62, 0.008), (0.885, 0.695, 0.008), (0.75, 0.695, 0.008)], "white")],
            doors=[[(0.985, 0.935, 0.02), (0.985, 0.42, 0.2), (0.90, 0.275, 0.08), (0.075, 0.275, 0.04), (0.075, 1.378, 0.04), (0.30, 1.375, 0.15), (0.50, 1.32, 0.06)],
                   [(0.075, 0.275, 0.04), (0.075, 1.378, 0.04), (-0.82, 1.383, 0.04), (-0.92, 0.95, 0.1), (-0.90, 0.72, 0.2), (-0.76, 0.42, 0.2), (-0.72, 0.275, 0.05)]],
            lids=[([(0.0, 0.565), (0.705, 0.565, 0.03), (0.715, 0.95)], "back"), ([(0.775, 0.955), (0.67, 1.385, 0.05), (0.0, 1.39)], "hatch"), ([(-1.72, 0.845, 0.02), (-1.85, 0.845, 0.02), (-1.85, 0.735, 0.02), (-1.72, 0.735, 0.02)], "side"),
                  ([(0.80, 1.12), (0.79, 2.33, 0.03), (0.0, 2.36)], "top")],
            bumper=(0.385, 0.52, "chrome"), chrome_edge=True, wood=[(2.20, 0.50, 0.03), (2.20, 0.735, 0.03), (1.1, 0.83, 0.1), (-2.28, 0.855, 0.03), (-2.28, 0.50, 0.03)], handles=([(0.22, 0.885), (-0.68, 0.893)], "chrome"),
            mirror=(0.70, 0.985, "chrome"), fire=1.0, floor=0.32, dash=0.42, cloth="#707e95", hard="#576578", roofing="#9ca2a8", spokes=(-12, 192), cards=[(0.1, 0.85, "crank"), (-0.8, 0.0, "crank")], seats=bench_seats, things=wagon_things,
            shelf=(-1.24, 0.62), brushed=[(0.72, 0.35, 0.18, 0.40)], swept=0.0)

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, upright=[(s, 0.583, 0.775, 0.008) for s in np.arange(0.0, 0.40, 0.040)], level=[(0.68, -0.405, 0.405, 0.012)], far=far)
        aerial(m, -0.70, 1.42, 0.92, far=far)
        if far:
            return
        # Seams between the boards, broken at doors and arches.
        reach = c.form.arch + 0.02
        for up in (0.30, 0.64):
            zs = np.linspace(2.17, -2.25, 23)
            tops = np.interp(-zs, (-2.20, -1.1, 2.28), (0.735, 0.83, 0.855)) - 0.012
            q = np.stack([zs, 0.512 + (tops - 0.512) * up], -1)
            ok = np.all([np.hypot(q[:, 1] - c.wheel, q[:, 0] - az) > reach for az in c.axles], 0)
            for run in np.split(np.arange(len(q)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if not ok[run[0]] or len(run) < 2:
                    continue
                run = np.unique(np.r_[run[::3], run[-1]])
                e = np.array([plan.body.flank(q[run] + (0, d)) + (0.0012, 0, 0) for d in (-0.0045, 0.0045)])
                for s in (1, -1):
                    sheet(m, e * (s, 1, 1), "rubber", (0.42, 0.30, 0.22, 0), flip=s < 0)
        # The whole framed in paler wood.
        p = plan.body.flank(curved(c.wood, 0.36, 2))
        p, n = round_the(plan.body, p)
        arch = c.form.arch + 0.02
        keep = np.all([(np.hypot(p[:, 1] - c.wheel, p[:, 2] - az) > arch) for az in c.axles], 0)
        for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(keep.astype(int))) + 1):
            if not keep[run[0]] or len(run) < 2:
                continue
            for s in (1, -1):
                q, k = (p[run], n[run]) if s > 0 else ((p[run] * (-1, 1, 1))[::-1], (n[run] * (-1, 1, 1))[::-1])
                ribbon(m, q, k, [(0.013, -0.001), (0.0, 0.009), (-0.013, -0.001)], "trim", plain("#b9a070", "trim"), closed=False)
        exhaust(m, c, -0.5)
        for s in (-1, 1):
            zs = (0.0, -0.65, -1.3, -1.85)
            q = plan.body.march(np.array([[s * 0.53, 1.6, z] for z in zs]), np.tile((0.0, -1, 0), (4, 1)), 0.5)
            for o in q:
                block(m, o - (0.018, 0.01, 0.028), o + (0.018, 0.036, 0.028), "chrome", CHROME)
            # Under the snow but where that has been brushed off.
            rod(m, q + (0, 0.042, 0), 0.012, "chrome", 5)
    return finish(Asset("wagon"), c, extra, load_=(860, 500))


def old_things(m: Fine, c: Car, b: Shell, far: bool, hook: tuple[float, float, float]) -> None:
    """Somebody's grandmother's car, whoever drives it now: a crocheted cover on the shelf, a present belted in behind."""
    hip = c.floor + 0.27
    cabin.present(m, (-0.36, hip + 0.01, -0.80), (0.36, 0.30, 0.30), "#a82a30", "#d9c98a", 10, far)
    if far:
        return
    cabin.present(m, (-0.32, hip + 0.313, -0.82), (0.22, 0.10, 0.20), "#e2ddcf", "#2f6a48", -14)
    y = c.shelf[1]
    pillow(m, (0.18, y + 0.052, -1.36), (0.12, 0.05, 0.065), "wool", plain("#c9a0a8", "wool"), 0.5, nu=14, nv=5)
    pillow(m, (0.18, y + 0.105, -1.36), (0.05, 0.03, 0.02), "paper", plain("#efeee8", "paper"), 0.8, nu=9, nv=4)
    cabin.book(m, (-0.24, y + 0.002, -1.36), (0.20, 0.025, 0.15), "#7a5a3a", 25)
    cabin.air_tree(m, (hook[0], hook[1] - 0.07, hook[2]), "#3f7a3a", 0.35)
    d = c.belt - 0.012
    block(m, (-0.60, d, 0.72), (-0.44, d + 0.05, 0.80), "cloth_plain", plain("#4a3528", "cloth_plain"), r=0.01)
    pillow(m, (0.52, d + 0.018, 0.80), (0.045, 0.016, 0.09), "wool", plain("#3a3a40", "wool"), 0.7, turn=60, nu=10, nv=3)


OLD = Car(
    Form(half=2.46, wide=0.90, edge=0.024, end=0.055, eaves=0.045, crown=0.016, bow=(0.05, 0.03), lead=(0.09, 0.04), axles=(1.52, -1.30), arch=0.372, cowl=1.12, tilt=0.010,
         low=[(-2.32, 0.24, 0.06), (2.25, 0.24, 0.06), (2.40, 0.34, 0.08), (2.445, 0.60, 0.1), (2.42, 0.815, 0.026), (1.10, 0.93, 0.6), (-1.2, 0.95, 0.8), (-2.42, 0.905, 0.026), (-2.46, 0.62, 0.15), (-2.43, 0.34, 0.08)],
         cabin=[(1.12, 0.86), (0.44, 1.345, 0.09), (0.2, 1.405, 0.6), (-0.92, 1.415, 0.6), (-1.13, 1.365, 0.10), (-1.62, 0.90), (-1.60, 0.86)],
         section=[(0.24, 0.052), (0.33, 0.018, 0.03), (0.52, 0.004, 0.1), (0.80, 0.0, 0.005), (0.95, 0.018)], side=[(0.90, 0.864), (1.15, 0.79, 0.15), (1.40, 0.662)],
         plan=[(0, 0), (1.6, 0.0, 0.5), (2.46, 0.02)], dome=(0.30, 0.48, 0.010, 0.016)),
    "#5f7690", wheel=0.315, belt=0.92, hub="wire", slid=0.36, seed=14, plate=0.71, levels=(0.792, 0.808),
    windows=[[(0.74, 0.985, 0.03), (0.37, 1.275, 0.07), (0.06, 1.318, 0.035), (0.04, 0.985, 0.03)], [(-0.04, 0.985, 0.03), (-0.02, 1.322, 0.035), (-0.70, 1.32, 0.06), (-0.86, 1.2, 0.08), (-0.88, 0.985, 0.03)]],
    screen=[(0.77, 0.958, 0.05), (0.625, 1.298, 0.05)], back=[(0.70, 0.985, 0.05), (0.57, 1.30, 0.06)],
    lamps=[([(0.0, 0.565), (0.33, 0.565, 0.006), (0.33, 0.775, 0.006), (0, 0.785)], "grille"), ([(0.365, 0.56, 0.01), (0.845, 0.56, 0.02), (0.845, 0.785, 0.02), (0.365, 0.785, 0.01)], "chrome"),
           ([(0.385, 0.61, 0.012), (0.59, 0.61, 0.012), (0.59, 0.765, 0.012), (0.385, 0.765, 0.012)], "head"), ([(0.61, 0.61, 0.012), (0.80, 0.61, 0.012), (0.80, 0.765, 0.012), (0.61, 0.765, 0.012)], "head"),
           ([(0.865, 0.575, 0.010), (1.05, 0.575, 0.010), (1.04, 0.775, 0.010), (0.865, 0.775, 0.010)], "amber")],
    tails=[([(0.36, 0.60, 0.015), (0.99, 0.60, 0.015), (0.99, 0.84, 0.015), (0.36, 0.84, 0.015)], "chrome"), ([(0.38, 0.62, 0.01), (0.54, 0.62, 0.01), (0.54, 0.82, 0.01), (0.38, 0.82, 0.01)], "white"), ([(0.56, 0.62, 0.01), (0.97, 0.62, 0.01), (0.97, 0.82, 0.01), (0.56, 0.82, 0.01)], "red")],
    doors=[[(0.945, 0.925, 0.02), (0.955, 0.42, 0.2), (0.88, 0.275, 0.08), (0.005, 0.275, 0.04), (0.005, 1.346, 0.04), (0.23, 1.342, 0.15), (0.44, 1.295, 0.06)],
           [(0.005, 0.275, 0.04), (0.005, 1.346, 0.04), (-0.74, 1.346, 0.08), (-0.92, 1.2, 0.1), (-0.955, 0.94, 0.1), (-0.92, 0.72, 0.2), (-0.78, 0.42, 0.2), (-0.74, 0.275, 0.05)]],
    lids=[([(0.80, -1.68), (0.79, -2.36, 0.04), (0.0, -2.385)], "top"), ([(0.80, 1.06), (0.79, 2.33, 0.03), (0.0, 2.365)], "top"), ([(-1.82, 0.87, 0.02), (-1.95, 0.87, 0.02), (-1.95, 0.76, 0.02), (-1.82, 0.76, 0.02)], "side")],
    bumper=(0.385, 0.52, "chrome"), moulding=(0.57, 0.034, "chrome"), chrome_edge=True, vinyl="#27303c", handles=([(0.15, 0.862), (-0.76, 0.872)], "chrome"), mirror=(0.65, 0.98, "chrome"),
    fire=0.94, floor=0.32, dash=0.40, cloth="#755056", hard="#624548", roofing="#a2989c", spokes=(-12, 192), cards=[(0.05, 0.8, "crank"), (-0.85, -0.05, "crank")], seats=bench_seats, things=old_things, shelf=(-1.14, 0.93),
    brushed=[(-0.70, 0.30, 0.18, 0.36)])


def sedan_old() -> Asset:
    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, OLD, plan, upright=[(s, 0.575, 0.772, 0.012) for s in np.arange(0.0, 0.32, 0.027)], far=far)
        aerial(m, 0.68, 1.38, 0.90, far=far)
        if far:
            return
        # The little figure of nothing that stands at the end of such bonnets.
        p = plan.body.march(np.array([[0.0, 1.2, 2.33]]), np.array([[0.0, -1, 0]]), 0.6)[0]
        block(m, p - (0.018, 0.004, 0.03), p + (0.018, 0.006, 0.03), "chrome", CHROME, r=0.003)
        rod(m, [p + (0, 0.004, 0), p + (0, 0.05, -0.012)], [0.004, 0.010], "chrome", 5, CHROME)
        exhaust(m, OLD, -0.5)
    return finish(Asset("sedan_old"), OLD, extra)


def new_seats(m: Fine, c: Car, far: bool) -> None:
    hip = c.floor + 0.25
    for s in (-1, 1):
        cabin.seat(m, c, s * 0.37, hip, 0.12, 0.25, far, high=0.31, flutes=0.0)
    cabin.seat(m, c, 0.0, hip, -0.80, 0.66, far, bench=3, rest=0.12, high=0.30, flutes=0.0)


def new_things(m: Fine, c: Car, b: Shell, far: bool, hook: tuple[float, float, float]) -> None:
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
    form = Form(half=2.42, wide=0.915, edge=0.075, end=0.14, eaves=0.09, crown=0.045, bow=(0.27, 0.20), lead=(0.20, 0.16), axles=(1.45, -1.29), arch=0.365, flare=0.010, cowl=1.25, tilt=0.020,
                low=[(-2.25, 0.21, 0.08), (2.15, 0.21, 0.08), (2.37, 0.30, 0.10), (2.42, 0.50, 0.16), (2.335, 0.70, 0.14), (1.95, 0.825, 0.9), (1.20, 0.952, 1.2), (-1.4, 0.995, 1.5), (-2.20, 0.985, 0.4), (-2.385, 0.915, 0.045), (-2.42, 0.58, 0.25), (-2.37, 0.30, 0.10)],
                cabin=[(1.34, 0.86), (0.42, 1.335, 0.7), (0.02, 1.43, 1.0), (-0.45, 1.435, 1.0), (-1.02, 1.345, 1.2), (-1.87, 0.92), (-1.85, 0.86)],
                section=[(0.21, 0.085), (0.32, 0.026, 0.05), (0.56, 0.0, 0.12), (0.735, 0.0, 0.012), (1.0, 0.062)], side=[(0.93, 0.832), (1.2, 0.745, 0.25), (1.43, 0.605)],
                plan=[(0, 0), (1.3, 0.0, 0.6), (2.42, 0.075)], waist=[(-1.8, 0.075), (-0.4, 0.0, 0.6), (2, 0)], proud=(0.33, 0.548, 0.013, 0.62), dome=(0.24, 0.50, 0.012, 0.07))
    c = Car(form, "#1f4a3a", wheel=0.315, belt=0.93, hub="cast", hub_color=(0.28, 0.28, 0.29, 0), slid=0.5, seed=21, wiped=True, warm=1.0, plate=0.70, levels=(0.722, 0.748),
            windows=[[(0.86, 1.005, 0.02), (0.86, 1.035, 0.02), (0.44, 1.25, 0.3), (0.06, 1.328, 0.03), (0.05, 1.005, 0.03)], [(-0.04, 1.005, 0.03), (-0.03, 1.332, 0.03), (-0.42, 1.332, 0.5), (-0.86, 1.235, 0.5), (-1.14, 1.075, 0.05), (-1.10, 1.01, 0.04)]],
            sail=[(0.88, 0.99), (0.88, 1.04), (1.02, 0.985, 0.01)], pillars=(-0.06, 0.07),
            screen=[(0.745, 0.985, 0.07), (0.57, 1.292, 0.10)], back=[(0.64, 1.035, 0.08), (0.50, 1.305, 0.12)],
            lamps=[([(0.0, 0.605), (0.23, 0.608, 0.03), (0.215, 0.672, 0.03), (0, 0.68)], "grille"), ([(0.36, 0.612, 0.04), (0.60, 0.597, 0.2), (0.75, 0.607, 0.03), (0.78, 0.715, 0.03), (0.60, 0.722, 0.2), (0.39, 0.672, 0.04)], "head"),
                   ([(0.768, 0.608, 0.02), (0.98, 0.64, 0.05), (0.97, 0.725, 0.04), (0.80, 0.718, 0.02)], "amber"), ([(0, 0.27), (0.42, 0.27, 0.03), (0.40, 0.355, 0.03), (0, 0.36)], "slot")],
            tails=[([(0.60, 0.70, 0.02), (0.99, 0.70, 0.07), (0.99, 0.85, 0.05), (0.61, 0.88, 0.03)], "red"), ([(0.43, 0.715, 0.04), (0.585, 0.705, 0.01), (0.592, 0.877, 0.01), (0.46, 0.865, 0.06)], "white")],
            doors=[[(1.03, 0.955, 0.02), (1.05, 0.7, 0.3), (1.0, 0.42, 0.2), (0.90, 0.275, 0.08), (0.0, 0.275, 0.05), (0.005, 1.362, 0.05), (0.42, 1.285, 0.4)],
                   [(0.0, 0.275, 0.05), (0.005, 1.362, 0.05), (-0.42, 1.365, 0.5), (-0.88, 1.27, 0.5), (-1.20, 1.085, 0.06), (-1.12, 0.86, 0.2), (-0.92, 0.55, 0.3), (-0.74, 0.275, 0.05)]],
            lids=[([(-1.78, 0.880, 0.03), (-1.93, 0.880, 0.03), (-1.93, 0.750, 0.03), (-1.78, 0.750, 0.03)], "side"), ([(0.72, 1.36), (0.70, 1.85, 0.4), (0.52, 2.20, 0.12), (0.22, 2.28, 0.3), (0.0, 2.288)], "top"), ([(0.0, 0.565), (0.6, 0.565), (0.93, 0.565), (1.13, 0.565)], "nose"),
                  ([(0.0, 0.565), (0.6, 0.565), (0.93, 0.565), (1.13, 0.565)], "tail"), ([(0.0, 0.66), (0.40, 0.66, 0.03), (0.41, 0.885)], "back"), ([(0.70, -1.98), (0.68, -2.20, 0.05), (0.41, -2.36)], "top")],
            bumper=(0.33, 0.548, "body"), moulding=(0.525, 0.040, "#1a3f31"), handles=([(0.16, 0.85), (-0.80, 0.865)], "body"), mirror=(0.93, 1.005, "body"),
            fire=1.12, floor=0.32, dash=0.50, cloth="#a09582", hard="#807663", roofing="#b0a89c", cards=[(0.06, 0.85, "switch"), (-0.95, -0.05, "switch")], seats=new_seats, things=new_things, shelf=(-1.10, 0.97), swept=0.42, brushed=[(0.55, 0.36, 0.26, 0.34)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, level=[(0.630, -0.22, 0.22, 0.010), (0.652, -0.215, 0.215, 0.010)], mat="plastic", tint=plain("#303236"), far=far)
        if not far:
            exhaust(m, c, -0.55, 0.265)
    return finish(Asset("sedan_new"), c, extra)


def pickup_seats(m: Fine, c: Car, far: bool) -> None:
    cabin.seat(m, c, 0.0, 0.92, 0.10, 0.74, far, bench=2, rest=0.0, high=0.33, flutes=0.0)


def pickup_things(m: Fine, c: Car, b: Shell, far: bool, hook: tuple[float, float, float]) -> None:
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
    form = Form(half=2.59, wide=0.96, edge=0.030, end=0.050, eaves=0.05, crown=0.018, bow=(0.05, 0.01), lead=(0.09, 0.02), axles=(1.62, -1.55), arch=0.432, flare=0.012, cowl=1.24,
                low=[(-2.50, 0.42, 0.05), (2.38, 0.37, 0.05), (2.55, 0.46, 0.06), (2.585, 0.80, 0.15), (2.56, 1.02, 0.028), (1.26, 1.155, 0.8), (-2.56, 1.165, 0.012), (-2.59, 0.80, 0.3), (-2.575, 0.48, 0.06)],
                cabin=[(1.24, 1.08), (0.64, 1.69, 0.12), (0.38, 1.775, 0.5), (-0.45, 1.785, 0.4), (-0.60, 1.73, 0.05), (-0.66, 1.1), (-0.655, 1.06)],
                section=[(0.40, 0.045), (0.50, 0.012, 0.04), (0.75, 0.0, 0.1), (1.02, 0.0, 0.006), (1.18, 0.022)], side=[(1.1, 0.905), (1.4, 0.84, 0.2), (1.79, 0.735)], plan=[(0, 0), (1.7, 0.0, 0.5), (2.59, 0.02)],
                dome=(0.42, 0.58, 0.016, 0.03))
    c = Car(form, "#8a2a22", wheel=0.365, belt=1.14, hub="steel", hub_color=(0.29, 0.29, 0.295, 0), slid=0.34, seed=28, plate=0.80, snow=0.12, levels=(1.012, 1.028),
            windows=[[(0.87, 1.215, 0.03), (0.56, 1.60, 0.08), (0.28, 1.685, 0.06), (-0.32, 1.69, 0.05), (-0.36, 1.215, 0.04)]],
            screen=[(0.80, 1.185, 0.06), (0.665, 1.64, 0.07)], back=[(0.62, 1.26, 0.06), (0.57, 1.63, 0.07)],
            lamps=[([(0.0, 0.70), (0.885, 0.70, 0.015), (0.885, 0.985, 0.015), (0, 0.985)], "chrome"), ([(0.0, 0.72), (0.49, 0.72, 0.008), (0.49, 0.965, 0.008), (0, 0.965)], "grille"),
                   ([(0.52, 0.82, 0.012), (0.835, 0.82, 0.012), (0.835, 0.965, 0.012), (0.52, 0.965, 0.012)], "head"), ([(0.52, 0.722, 0.010), (0.845, 0.722, 0.010), (0.845, 0.80, 0.010), (0.52, 0.80, 0.010)], "amber")],
            tails=[([(0.80, 0.80, 0.004), (0.975, 0.80, 0.004), (0.975, 1.08, 0.012), (0.80, 1.08, 0.012)], "red"), ([(0.80, 0.70, 0.012), (0.975, 0.70, 0.012), (0.975, 0.785, 0.004), (0.80, 0.785, 0.004)], "white")],
            doors=[[(1.04, 1.13, 0.02), (1.05, 0.62, 0.2), (0.97, 0.47, 0.08), (-0.435, 0.47, 0.05), (-0.43, 1.725, 0.07), (0.30, 1.72, 0.3), (0.62, 1.62, 0.08)]],
            lids=[([(0.775, 0.66), (0.775, 1.4)], "back"), ([(0.0, 0.665), (0.775, 0.665)], "back"), ([(0.87, 1.20), (0.855, 2.47, 0.04), (0.0, 2.50)], "top"), ([(-0.708, 0.40), (-0.708, 1.30)], "slit"),
                  ([(-0.92, 1.02, 0.03), (-1.08, 1.02, 0.03), (-1.08, 0.88, 0.03), (-0.92, 0.88, 0.03)], "side")],
            bumper=(0.46, 0.62, "chrome"), moulding=(0.72, 0.040, "chrome"), skirt=(0.70, "#c8bea6"), chrome_edge=False, bed=(-2.50, -0.78, 0.72), handles=([(-0.28, 1.06)], "chrome"), mirror=(0.80, 1.215, "chrome"),
            fire=1.08, rear=-0.56, floor=0.62, dash=0.42, driver=0.38, cloth="#877560", hard="#6b5c4e", roofing="#9e978a", spokes=(-12, 192, 270), cards=[(-0.35, 0.85, "crank")], seats=pickup_seats, things=pickup_things, brushed=[(0.72, 0.82, 0.18, 0.36)])

    def extra(m: Fine, far: bool, plan: Plan) -> None:
        bars(m, c, plan, upright=[(s, 0.725, 0.96, 0.008) for s in np.arange(0.06, 0.48, 0.072)], level=[(0.843, -0.49, 0.49, 0.022)], far=far)
        aerial(m, 0.76, 1.50, 1.11, far=far)
        bed(m, c, plan, far)
        if not far:
            exhaust(m, c, -0.6, 0.42)
        # A shovel standing in the bed, left there since the drive.
        m.push((0.5, 1.3, 0.74), pitch=-38, roll=8, scale=0.92)
        m.tube([(0, 0, 0), (0, 0, 1.02)], 0.016, "wood_raw", 3 if far else 6)
        m.tube([(-0.06, 0, 1.1), (-0.05, 0, 1.03), (0, 0, 1.0), (0.05, 0, 1.03), (0.06, 0, 1.1)], 0.011, "rubber", 3 if far else 5)
        m.tube([(-0.065, 0, 1.1), (0.065, 0, 1.1)], 0.014, "rubber", 3 if far else 6)
        m.pop()
    return finish(Asset("pickup"), c, extra)


def rail_snow(m: Fine, p: Array, out: Array, wide: Array, high: Array, far: bool) -> None:
    """A low loaf along a narrow ledge."""
    a = np.linspace(-0.2, np.pi + 0.2, 4 if far else 6)
    rows = np.array([p + out * (np.cos(t) * wide)[:, None] + np.array([0, 1.0, 0]) * (np.sin(t) * high - 0.002)[:, None] for t in a])
    n = np.cross(rows[1, 1] - rows[1, 0], rows[2, 0] - rows[1, 0])
    sheet(m, rows, "snow", flip=n[1] < 0)


def bed(m: Fine, c: Car, plan: Plan, far: bool) -> None:
    """The box behind the cab: its inner walls, a ribbed floor, the housings of the wheels."""
    z0, z1, floor = c.bed
    x1 = c.wide - 0.085
    paint = np.array(plain(c.color, "car"))
    zs = np.linspace(z1, z0, 3 if far else 8)
    top = lambda x, z: plan.body.trace(np.stack([x, np.full(len(x), 1.5), z], -1), np.array([0.0, -1, 0]), 1.0, plan.body.low)[:, 1]
    tint = np.array([np.tile(paint * k, (len(zs), 1)) for k in (0.42, 0.8)])
    for s in (1, -1):
        y = top(np.full(len(zs), x1), zs)
        p = np.array([np.stack([np.full(len(zs), s * x1), h, zs], -1) for h in (np.full(len(zs), floor), y)])
        sheet(m, p, "car", tint, flip=s > 0)
        r = c.form.arch + 0.02
        t = np.linspace(np.arcsin(np.clip((floor - c.wheel) / r, -1, 1)), np.pi - np.arcsin(np.clip((floor - c.wheel) / r, -1, 1)), 4 if far else 9)
        q = np.array([np.stack([np.full(len(t), s * x), c.wheel + r * np.sin(t), c.axles[1] + r * np.cos(t)], -1) for x in (x1, 0.51)])
        sheet(m, q, "car", paint * 0.6, flip=s < 0)
        put(m, q[1], [range(len(t)) if s < 0 else range(len(t))[::-1]], "car", paint * 0.5)
    xs = np.linspace(-x1, x1, 3 if far else 8)
    for z, flip in ((z1, False), (z0, True)):
        y = top(xs, np.full(len(xs), z))
        sheet(m, np.array([np.stack([xs, h, np.full(len(xs), z)], -1) for h in (np.full(len(xs), floor), y)]), "car", np.array([np.tile(paint * k, (len(xs), 1)) for k in (0.42, 0.8)]), flip=not flip)
    # Snow along the rails and the tailgate, trodden off where the shovel went in.
    rng = np.random.default_rng(c.seed)
    k = 6 if far else 15
    for s in (1, -1):
        zz = np.linspace(z1 + 0.02, z0 + 0.02, k)
        xx = np.full(k, x1 + 0.036)
        lump = np.clip(0.8 + 0.3 * np.sin(zz * 5 + rng.uniform(0, 6)) + 0.2 * np.sin(zz * 13 + rng.uniform(0, 6)), 0.25, 1.2) * np.minimum(1, np.minimum(np.arange(k), np.arange(k)[::-1]) + 0.05)
        line_ = np.stack([s * xx, top(xx, zz), zz], -1)
        rail_snow(m, line_, np.array([1.0, 0, 0]), 0.040 * np.sqrt(lump), 0.055 * lump, far)
    xx = np.linspace(-x1 + 0.03, x1 - 0.03, k)
    lump = np.clip(0.75 + 0.3 * np.sin(xx * 6 + 1) + 0.2 * np.sin(xx * 15), 0.2, 1.2) * np.minimum(1, np.minimum(np.arange(k), np.arange(k)[::-1]) + 0.05)
    zz = np.full(k, z0 - 0.036)
    rail_snow(m, np.stack([xx, top(xx, zz), zz], -1), np.array([0, 0, 1.0]), 0.036 * np.sqrt(lump), 0.05 * lump, far)
    # The floor, but for where the wheels' housings stand in it.
    x = np.array([-x1, -0.51, 0.51, x1]) if far else np.linspace(-x1, x1, 25)
    n, r = len(x), c.form.arch + 0.01
    z = np.array([z0, c.axles[1] - r, c.axles[1] + r, z1])
    only = np.ones((3, n - 1), bool)
    only[1] = np.abs(x[:-1] + x[1:]) / 2 < 0.51
    y = floor + (0.0 if far else 0.007) * np.where((np.arange(n) // 2) % 2, 1, -1)
    sheet(m, np.array([np.stack([x, np.broadcast_to(y, n), np.full(n, z)], -1) for z in z]), "car", paint * 0.5, flip=True, smooth=False, only=only)


def sedan_buried() -> Asset:
    """Nobody has been out for days: a car under forty centimetres. The wind heaped it to the roof on one side; on the other a strip of window, a mirror, a tail lamp and the aerial still show."""
    a = Asset("sedan_buried")
    c = replace(OLD, seed=33, frost=1.15, slid=0.0)
    plan = Plan(c)
    b, f = plan.body, plan.solid
    rooms = {far: Room(c, plan, far) for far in (False, True)}
    h = 0.045
    x, z = np.arange(-2.7, 2.701, h), np.arange(-4.1, 4.101, h)
    gx, gz = np.meshgrid(x, z, indexing="ij")
    rng = np.random.default_rng(5)
    noise = lambda cells: clay.noise((*gx.shape, 1), cells, h, rng)[..., 0]
    big, mid, small = noise(1.1), noise(0.45), noise(0.16)
    # The metal under the windows seen from above, and where the glass house stands on it.
    down = np.array([0.0, -1, 0])
    over = np.stack([gx, np.full(gx.shape, 1.3), gz], -1)
    low = b.trace(over, down, 1.3, b.low)[..., 1]
    on = low > 0.6
    house = b.trace(np.stack([gx, np.full(gx.shape, 1.6), gz], -1), down, 1.6, b.cab)[..., 1] > 1.0
    lee = ease(-0.55, 0.35, gx)  # 0 where the wind came from.
    # Thinner toward nose and tail, where the wind came round.
    load_ = 0.33 + 0.05 * big + 0.03 * mid - 0.11 * ease(1.55, 2.5, np.abs(gz)) - 0.03 * ease(0.45, 0.9, np.abs(gx))
    hill = np.where(on, low + load_, 0.0)
    # Against the cabin it lies as deep as it was blown: to the roof on the one side, to the foot of the glass on the other; glass at both ends keeps its slope of snow.
    ends = ease(0.30, 0.62, gz) + ease(-0.95, -1.25, gz)
    hill = np.where(house, (1 - ends) * (1.30 - 0.33 * lee) + ends * (1.38 - 0.05 * lee), hill)
    beside = (np.abs(gx) > 0.66) & on & (gz < 0.85) & (gz > -1.25)
    hill = np.where(beside, 1.24 - 0.30 * lee + 0.05 * mid, hill)
    # One corner of the tail is bare: somebody looked whether it was still theirs.
    gone = np.clip(1.5 * np.exp(-(((gx - 1.02) / 0.58) ** 2 + ((gz + 2.62) / 0.60) ** 2) ** 1.3) - 0.12 + 0.22 * small + 0.12 * mid, 0, 1)
    hill = hill * (1 - gone * np.where(hill > 0.5, 0.80, 0))
    # It leans on the car as steeply as snow will lie, less so where it was blown out thin; from every side alike, or it would hang in curtains.
    core = hill.copy()
    kx, kz = np.arange(-34, 35), np.arange(-34, 35)
    for i in kx:
        for k in kz:
            far_ = np.hypot(i, k) * h
            if 0 < far_ < 1.5:
                # Steep under its own edge, then flattening out; the wind side (toward +x from the car's -x flank) runs out longest.
                fall = 1.25 * (1 - np.exp(-far_ / (0.36 + 0.26 * max(0.0, -i * h / far_)))) + 0.10 * far_
                moved = np.roll(np.roll(core, i, 0), k, 1) - fall
                hill = np.maximum(hill, moved)
    wide = soft(hill, 16)
    hill = soft(hill, 7)
    t = ease(0.60, 0.12, hill)
    hill = hill * (1 - t) + wide * t + (0.022 * big + 0.02 * mid + 0.006 * small) * np.clip(hill / 0.3, 0, 1)
    # And runs out well under the lawn's own snow: that slopes by a hand's breadth here, and a rim in the air shows as torn paper.
    edge = np.minimum(1 - np.abs(gx) / 2.7, 1 - np.abs(gz) / 4.1)
    hill = hill * ease(0.0, 0.26, edge) - 0.22 * ease(0.30, 0.0, edge) - 0.012
    roof = load(f, 0.37, lambda px, pz, py: (py > 1.24) * (0.95 - 0.10 * px / c.wide + 0.05 * np.sin(pz * 2.2)), seed=7, sag=0.075, torn=0.05, floor=1.2)
    y = np.arange(-0.36, 1.95, h)
    drift = (y[None, :, None] - hill[:, None]) * 0.8
    grid = np.stack(np.broadcast_arrays(x[:, None, None], y[None, :, None], z[None, None, :]), -1)
    inside = np.all((grid > roof.lo + 0.02) & (grid < roof.lo + (np.array(roof.f.shape) - 2) * roof.h), -1)
    cap = np.full(drift.shape, 0.3)
    cap[inside] = roof.at(grid[inside])
    g = Field(clay.blur(np.minimum(drift, cap).astype(np.float32), 1), np.array([x[0], y[0], z[0]]), h)

    def draw(m: Fine, far: bool) -> None:
        lay(m, g, 1050 if far else 4950, "snow", drop=lambda p: np.minimum(p[:, 1] + 0.27, f.at(p) + 0.05), far=far)
        n = m.triangles
        metal(m, c, plan, far)
        seals(m, c, plan, far)
        drip(m, c, plan, far)
        mouldings(m, c, plan, far)
        bumpers(m, c, plan, far)
        # The strip of window that shows has somebody's car behind it like any other.
        room, start = rooms[far], len(m.faces)
        if not far:
            shoulder(m, c, plan)
        room.draw(m)
        held = ((start, len(m.faces)),)
        z0 = cabin.dash(m, c, far, room)
        cabin.wheel(m, c, z0, far)
        c.seats(m, c, far)
        cabin.mirror(m, c, b.end(np.array([[0.0, plan.fore[:, 1].max() - 0.02]]), 1, 0.03)[0], far)
        if not far:
            room.doors(m)
            room.belts(m, c.cards[0][0] - 0.05)
        rime(m, c, plan, far, lambda p: g.at(p) < 0.03)
        mirrors(m, c, plan, far, (1,))  # The other is somewhere in the drift.
        if not far:
            lamps(m, c, plan)
            handles(m, c, plan)
            plate(m, c, plan)
            ledges(m, c, plan, np.random.default_rng(3))
        else:
            hints(m, c, plan)
        polish(m)
        # A rag on the aerial, so that the plough sees it.
        aerial(m, 0.68, 1.38, 0.95, 0.95, far=far)
        k = 5
        u = np.linspace(0, 1, k)
        rag = np.array([np.stack([0.70 + 0.012 * np.sin(u * 7), 1.80 + v * (1 - 0.25 * u) - 0.05 * u**2, 1.30 - 0.13 * u], -1) for v in (-0.045, 0.03)])
        for flip in (False, True):
            sheet(m, rag, "cloth_plain", plain("#a82c28", "cloth_plain"), flip=flip)
        print("   ", "far " if far else "near", "snow", n, "all", m.triangles, "unseen", unseen(m, (c.wide, c.half), far, held=held), flush=True)
    both(a, draw)
    a.pane = glazing(c, plan)
    a.solid_box(-1.1, -2.6, 1.05, 2.6, 1.4)
    return a


ASSETS = [van, wagon, sedan_old, sedan_new, pickup, sedan_buried]
