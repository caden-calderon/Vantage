"""What answers to a visitor in this house (docs/DEEDS.md): two bays of the library's shelves, which are a door and have begun to open by the time one is upstairs; a tick in the register for every house one has been to tonight; a grain of light in
every house of the model, while the real one has light. Each is a shape of its own, in a box that nothing else reaches into."""

from __future__ import annotations

import math

import numpy as np
from cabooks import HEAD, carcass, fill
from calibrary import FACE, PIVOT
from camodel import HIGH, bulbs
from caplan import CASE, DOORWAY, FLOOR, LEFT, UP, Y0
from caplan import HEAD as TOP_STEP
from casecret import tick_place
from cawalls import BRASS, SECRET
from kit import Asset, Mesh, srgb
from things import at, dim, glow

EAST = -1.75
GAP = 0.0035
"""Air to the bays on either side of it."""
WIDE = DOORWAY[1] - DOORWAY[0] - 2 * GAP
LOW, HIGH_ = 0.0060, HEAD - 0.0075
"""Its under and its upper edge: it hangs, and runs on one wheel."""
BACK = 0.0045
"""How far its back stays off the wall's plane."""
SWUNG = 97.0
"""How far it stands open (degrees)."""


def case(a: Asset, opened: bool = False) -> None:
    """Shut, unless one only wants to look at it open. In the frame of the shelves: x from the garden's end toward the street, y 0 the wall."""
    p, rng = a.near, np.random.default_rng(1540)
    with at(p, (*PIVOT, 0), -SWUNG if opened else 0.0), at(p, (EAST - PIVOT[0], DOORWAY[1] - GAP - PIVOT[1], 0), -90):
        with at(p, (0, -BACK, 0)):
            carcass(p, 2, WIDE / 2, CASE - BACK, ends=(True, True), head=HIGH_, low=LOW)
            for i in range(2):  # bought by the yard, all of one height in their sets; nobody has ever taken one out
                fill(p, i, rng, wide=WIDE / 2, deep=CASE - BACK, unread=True)
            behind(p)
        a.solid_box(0.004, -CASE + 0.004, WIDE - 0.004, -BACK - 0.001)
    if not opened:
        up = float(p.world((0, 0, 0))[2])
        a.deed("up", (LEFT, Y0, 1.15, TOP_STEP + 1.0), on="enter", upper=True)
        a.piece("case", (FACE - 0.0065, DOORWAY[0] + 0.0015, up + 0.0016), (EAST + 0.045, DOORWAY[1] - 0.0015, up + HEAD - 0.0035), "swings", "up", hinge=PIVOT, turn=-SWUNG, takes=3.2)


def behind(p: Mesh) -> None:
    """Its back, which one sees only when it stands open: boards, two battens and a brace, a leather loop to pull it to, the wheel."""
    t = dim(SECRET, 0.90)
    back = lambda x0, z0, x1, z1, y, c: p.poly([(x1, y, z0), (x0, y, z0), (x0, y, z1), (x1, y, z1)], "trim", c)
    back(0, LOW, WIDE, HIGH_, 0.0, t)
    for i in range(1, 9):
        x = WIDE * i / 9
        back(x - 0.0022, LOW, x + 0.0022, HIGH_, 0.0006, dim(t, 0.4))
    for z in (0.32, 1.78):
        p.bevel_box((0.045, 0.0008, z), (WIDE - 0.045, 0.024, z + 0.11), 0.004, "trim", t)
        for x in (0.10, 0.4, 0.8, WIDE - 0.10):
            for dz in (0.03, 0.08):
                p.tube([(x, 0.0235, z + dz), (x, 0.0253, z + dz)], 0.0045, "metal", 8, srgb("#5a564e", "metal"))
    q = np.array([(0.09, 0.432), (0.17, 0.432), (WIDE - 0.09, 1.778), (WIDE - 0.17, 1.778)])
    v = np.array([(x, y, z) for y in (0.001, 0.021) for x, z in q])
    p.add(v, [(7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], "trim", dim(t, 0.97))
    x = WIDE - 0.075  # the loop, dark with hands
    w = np.linspace(0, math.pi, 11)
    p.tube(np.c_[np.full(11, x), 0.002 + 0.034 * np.sin(w), 1.02 - 0.075 * np.cos(w)], 0.0065, "rubber", 8, srgb("#5a3420", "rubber"), caps=False)
    for z in (0.945, 1.095):
        p.bevel_box((x - 0.013, 0.0004, z - 0.018), (x + 0.013, 0.008, z + 0.018), 0.002, "metal", BRASS)
    with at(p, (WIDE - 0.075, -CASE / 2, 0.0)):  # the wheel that wrote the arc
        p.tube([(-0.012, 0.0, 0.0315), (0.012, 0.0, 0.0315)], 0.029, "rubber", 20, (0.6, 0.6, 0.6, 0))
    back(0, LOW, WIDE, LOW + 0.0005, -CASE + BACK + 0.03, t)


# --- The register
def ticks(a: Asset, every: bool = True) -> None:
    """One for each house, each a little other than the last; the ink still stands on the paper. They lie as the page slopes, a hair over it, inside their own column, so that the box round each holds nothing else. The fourteenth is no piece: it is there."""
    p, rng = a.near, np.random.default_rng(1953)
    for i in range(14):
        q = tick_place(i)
        x, y, z = q["at"]
        if i == 13 or every:
            k = float(rng.uniform(0.90, 1.12))
            v0 = len(p.verts)
            with at(p, (x + float(rng.normal(0, 0.0003)), y, z), pitch=q["tilt"]), at(p, (0, 0, 0), float(rng.normal(0, 5)), scale=(2.1 * k, 2.1 * k, 1.5)):
                tick(p, 1.0 if i < 13 else 1.25)
            o = np.vstack(p.verts[v0:])
            if i < 13:
                a.piece(f"tick_{q['house']}", (o - 0.00012).min(0).tolist(), (o + 0.00012).max(0).tolist(), "comes", f"been:{q['house']}")


def tick(p: Mesh, wet: float) -> None:
    """Down short, up long, thick where the pen turned: a ridge of ink that catches the lamp."""
    way = np.array([(-0.0021, 0.0004), (-0.0015, -0.0006), (-0.0008, -0.0016), (-0.0002, -0.0006), (0.0008, 0.0014), (0.0019, 0.0031), (0.0029, 0.0044)])
    half = np.array([0.00022, 0.00038, 0.00055, 0.00046, 0.00036, 0.00027, 0.00012]) * wet
    d = np.gradient(way, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    lift = np.array([0.00010, 0.00016, 0.00024, 0.00020, 0.00016, 0.00012, 0.00008]) * wet
    v = np.vstack([np.c_[way - n * half[:, None], np.zeros(7)], np.c_[way, lift], np.c_[way + n * half[:, None], np.zeros(7)]])
    f = [(r * 7 + i, r * 7 + i + 1, (r + 1) * 7 + i + 1, (r + 1) * 7 + i) for r in (0, 1) for i in range(6)]
    p.add(v, f, "glaze", srgb("#161d38", "glaze"), smooth=True)


# --- The model
def grains(a: Asset) -> None:
    """What burns in each of the thirteen, for as long as the real one has light: a block of glow behind the cut-out windows, as large as fits without touching a wall."""
    p = a.near
    up = float(p.world((0, 0, 0))[2])
    for b in bulbs():
        (x, y, _), (w, d, eave) = b["at"], b["size"]
        t = math.radians(b["yaw"])
        s = (min(w, d) / 2 - 0.0035) / (abs(math.cos(t)) + abs(math.sin(t)))
        z0, z1 = HIGH + 0.0040, HIGH + min(eave, 0.055) - 0.0045
        o = [((x + s * math.cos(q)), (y + s * math.sin(q))) for q in np.arange(12) / 12 * 2 * math.pi]
        n, warm, hot = 12, glow("#ff9c44", 0.75), glow("#ffb258", 1.30)
        v = np.array([(u, w_, z) for z in (z0, (z0 + z1) / 2, z1) for u, w_ in o])
        ink = np.array([c for c in (warm, hot, warm) for _ in range(n)])
        p.add(v, [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for r in (0, 1) for i in range(n)], "lit", ink, smooth=True)
        a.piece(f"grain_{b['house']}", (x - s - 0.0008, y - s - 0.0008, up + z0 - 0.0008), (x + s + 0.0008, y + s + 0.0008, up + z1 + 0.0008), "burns", f"lit:{b['house']}")


def faint(dye: np.ndarray, much: np.ndarray | list[float]) -> np.ndarray:
    """Tints of `lit` for very little light. The page keeps a tint in eight bits: a strength of 0.0056 becomes one of 255 steps or none, so strength stays at one step and the colour carries what is more or less."""
    return np.c_[np.outer(np.asarray(much) * 255 * WEAK, dye), np.full(len(much), 1 / 255)]


def spill(p: Mesh) -> None:
    """What falls out into the library while the case stands open, as sheets of light a hair over what they fall on: from the strip over the pigeonholes a broad patch whose edge grows softer the farther it reaches, from the desk lamp a fainter one that
    slants away toward the street, a breath on the ceiling's edge and on the boards of the open leaf."""
    warm = np.array(glow("#ffa850", 1.0)[:3])
    strip = [np.array((-0.10, 6.0 + d, 1.74)) for d in np.linspace(-0.28, 0.28, 9)]
    desk = [np.array((-1.11 + d, 7.60 + d, 1.05)) for d in (-0.05, 0.0, 0.05)]
    leaf = lambda x: DOORWAY[1] - 0.03 + 0.12 * (x - PIVOT[0]) * -1  # the open leaf, which stands in the way on the garden's side

    def lit(q: np.ndarray, up: float) -> float:
        """How much of the two lamps a spot sees through the opening."""
        much = 0.0
        for lamps, k in ((strip, 1.0 / 9), (desk, 0.55 / 3)):
            for s in lamps:
                d = q - s
                clear = True
                for x in (-1.65, EAST, FACE):
                    t = (x - s[0]) / d[0]
                    c = s + d * t
                    clear &= bool(DOORWAY[0] + 0.01 < c[1] < DOORWAY[1] - 0.01 and c[2] < HEAD - 0.03)
                if clear:
                    much += k * abs(d[2]) * up / float(d @ d) ** 1.5
        return much

    def sheet(xs: np.ndarray, ys: np.ndarray, z: float, dye: tuple[float, float, float], peak: float) -> None:
        q = [(x, y) for y in ys for x in xs]
        a = np.array([lit(np.array((x, y, 0.0)), 1.0) if y < leaf(x) else 0.0 for x, y in q])
        # What the room's own white boards give back: a wide, soft glow round it
        soft = np.array([0.030 * math.exp(-(((x + 2.3) / 0.75) ** 2) - ((y - 6.0) / 0.55) ** 2) for x, y in q])
        a = a.reshape(len(ys), len(xs))
        for _ in range(2):  # neither lamp is a point
            b = np.pad(a, 1, mode="edge")
            a = (b[1:-1, 1:-1] * 2 + b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:]) / 6
        rim = np.minimum.reduce([np.clip((np.array([x for x, _ in q]) + 4.35) / 0.5, 0, 1), np.clip((np.array([y for _, y in q]) - 3.95) / 0.5, 0, 1)])
        much = (a.ravel() + soft) * rim * peak
        n = len(xs)
        f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(ys) - 1) for i in range(n - 1)]
        f = [g for g in f if max(much[k] for k in g) > 2e-5]
        p.add(np.array([(x, y, z) for x, y in q]), f, "lit", faint(warm * dye, much), smooth=True)

    oak, wool = (0.62, 0.50, 0.42), (0.42, 0.22, 0.20)
    x0, x1, y0, y1 = -4.35, FACE, 3.95, DOORWAY[1] + 0.02
    edge, end = -2.78, 5.18  # of the rug
    line = lambda a, b, n: np.linspace(a, b, n)
    sheet(line(edge, x1, 13), line(y0, end, 14), 0.0024, oak, PEAK)
    sheet(line(x0, x1, 32), line(end, y1, 24), 0.0024, oak, PEAK)
    sheet(line(x0, edge, 21), line(y0, end, 14), 0.0125, wool, PEAK)
    # The ceiling's edge over the opening; the leaf's boards
    xs, ys = line(-2.75, FACE - 0.08, 7), line(5.0, 6.8, 13)
    v = np.array([(x, y, 2.4385) for y in ys for x in xs])
    much = [0.05 * PEAK * math.exp(-(((x + 2.15) / 0.24) ** 2) - ((y - 6.0) / 0.42) ** 2) * float(np.clip((x + 2.75) / 0.2, 0, 1)) for y in ys for x in xs]
    p.add(v, [(j * 7 + i, (j + 1) * 7 + i, (j + 1) * 7 + i + 1, j * 7 + i + 1) for j in range(12) for i in range(6)], "lit", faint(warm * (0.8, 0.72, 0.62), much), smooth=True)
    with at(p, (*PIVOT, 0), -SWUNG), at(p, (EAST - PIVOT[0], DOORWAY[1] - GAP - PIVOT[1], 0), -90):
        xs, zs = line(0.0, WIDE, 11), line(0.02, HIGH_ - 0.02, 12)
        v = np.array([(x, 0.0275, z) for z in zs for x in xs])
        much = [0.11 * PEAK * math.exp(-(((x - 0.22) / 0.42) ** 2) - ((z - 1.25) / 0.85) ** 2) * float(np.clip((WIDE - x) / 0.3, 0, 1)) for z in zs for x in xs]
        p.add(v, [(j * 11 + i + 1, j * 11 + i, (j + 1) * 11 + i, (j + 1) * 11 + i + 1) for j in range(11) for i in range(10)], "lit", faint(warm * (0.8, 0.72, 0.55), much), smooth=True)


WEAK = 0.10
"""Judged on the page, by tape."""
PEAK = 0.035
"""Alpha of `lit` where a lamp of one would fall square from a metre off: what comes of it is at most about 0.009, a tenth of the table lamp's."""


def answers(a: Asset) -> None:
    """All of them, in the frame of the ground floor."""
    case(a)
    ticks(a)
    grains(a)


__all__ = ["FLOOR", "UP", "answers", "case", "grains", "spill", "ticks"]
