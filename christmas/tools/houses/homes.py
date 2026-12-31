"""Thirteen homes and who lives in them. x to the right as seen from the street, y into the lot, metres; tools/plan.py says where each drive meets its garage."""

from __future__ import annotations

import math

import behind
import numpy as np
from extras import (
    attic,
    back_stoop,
    cooler,
    iron_post,
    mat,
    meter,
    newspaper_box,
    number,
    post,
    rail,
    stoop,
    tap,
    vents,
)
from fittings import catch
from green import bush, garland, wreath
from kit import PLAIN, Mesh
from lights import (
    EAVE,
    FACTORY,
    WHITE_WIRE,
    cord,
    down,
    fallen,
    feed,
    icicle_lights,
    lantern,
    mains,
    outlet,
    spiral,
    string,
)
from roof import (
    SNOW,
    Roof,
    antenna,
    chimney,
    dish,
    downspout,
    drain,
    gable_front,
    heap,
    icicles,
    outdoors,
    peak,
    pipe,
    rake_line,
    roof,
    shed_porch,
)
from shell import BLACK, WHITE, House, Rect, Tint, coat, hue, lay, ring

DH2 = (("dh", 1), ("dh", 1))
PICTURE = (("dh", 1), ("fix", 2.0), ("dh", 1))
SLIDE = (("slide", 1),)
BRICK, OLD, TAN = ("brick", PLAIN), ("brick_old", PLAIN), ("brick_tan", PLAIN)


def eave(r: Roof, x0: float, x1: float) -> list[tuple[float, float, float]]:
    """Where bulbs are clipped to the gutter of a roof that leans to the street."""
    return [(x0, r.y0 - 0.18, r.z - 0.115), (x1, r.y0 - 0.18, r.z - 0.115)]


def bay(h: House, x: float, middle: float, side: float, z0: float, tall: float, skin: tuple[str, Tint], sill: tuple[str, Tint], candles: int = 0) -> Rect:
    """Three windows standing out of the wall at an angle, on a base to the ground. Gives the opening behind them."""
    out = side * math.sqrt(0.5)
    a, b, l, r = x - middle / 2 - out, x + middle / 2 + out, x - middle / 2, x + middle / 2
    top = z0 + tall + 0.14
    h.holes.append((a, z0, b, z0 + tall))
    for p, yaw, w, kind in (((a, 0, 0), -45, side, "dh"), ((l, -out, 0), 0, middle, "fix"), ((r, -out, 0), 45, side, "dh")):
        with h.wall(p, yaw, w, -0.3, top, skin):
            h.window(w / 2, z0, w - 0.2, tall, ((kind, 1),), behind="room", sill_of=sill, trim=0.06)
            if kind == "dh":
                for k in range(candles):
                    h.candle(w / 2 + (k - (candles - 1) / 2) * 0.085, z0 + (0.05 if k == candles // 2 else 0), 0.11, 0.12)
    plan = [(a, 0.0), (l, -out), (r, -out), (b, 0.0)]
    h.m.poly([(u, v + 0.05, z0 - 0.005) for u, v in plan], "trim", WHITE)
    h.m.poly([(u, v + 0.05, z0 + tall + 0.01) for u, v in plan[::-1]], "trim", WHITE)
    if h.fine:
        h.a.solid_poly(plan)
    return a, z0, b, z0 + tall


def way_out(h: House, x: float, floor: float, tint: Tint = WHITE) -> None:
    """The kitchen door stands open on the yard: a frame, a sill, and the hole. Its leaf hangs indoors. x: its middle, along the wall that is being built."""
    r = (x - 0.455, floor, x + 0.455, floor + 2.05)
    h.way(r)
    ring(h.m, r, 0.09, -0.03, 0.0, "trim", tint, inner=0.09, grow=True)
    h.m.box((r[0], -0.04, floor - 0.03), (r[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")


def deck(h: House, x0: float, x1: float, wall: float, out: float, z: float) -> None:
    """A deck nobody has swept: joists on posts, a rail on three sides, stairs down at its right end (x1)."""
    m, wood, y1, dim = h.m, "planks", wall + out, (0.4, 0.4, 0.4, 0.1)
    m.box((x0, wall, z - 0.03), (x1, y1, z), wood)
    m.box((x0 + 0.04, wall, z - 0.24), (x1 - 0.04, y1 - 0.04, z - 0.03), wood, dim, skip="tf")
    heap(h, x0, x1, wall + 0.02, y1, z, 0.17, 0.03, 0.6)
    s0, s1 = y1 - 1.0, y1 - 0.06  # the stairs' width
    for x in (x0 + 0.05, (x0 + x1) / 2, x1 - 0.05):
        m.box((x - 0.045, y1 - 0.09, -0.3), (x + 0.045, y1, z + 0.95), wood, skip="b")
    for x in (x0 + 0.05, x1 - 0.05):
        m.box((x - 0.045, wall + 0.001, z - 0.1), (x + 0.045, wall + 0.09, z + 0.95), wood, skip="bf")
    m.box((x1 - 0.095, s0 - 0.09, z - 0.1), (x1 - 0.005, s0, z + 0.95), wood, skip="b")
    for (ax, ay), (bx, by) in (((x0 + 0.05, wall + 0.06), (x0 + 0.05, y1 - 0.05)), ((x0 + 0.05, y1 - 0.05), (x1 - 0.05, y1 - 0.05)), ((x1 - 0.05, wall + 0.06), (x1 - 0.05, s0 - 0.05))):
        rail(h, [(ax, ay, z), (bx, by, z)], 0.92, kind="wood", tint=(0.42, 0.4, 0.37, 0.2), posts=False, snow=0.07, solid=False)
    # Down, eight risers.
    n, tread = 8, 0.26
    rise = z / n
    for k in range(1, n):
        a, t = x1 + (k - 1) * tread, z - k * rise
        m.box((a - 0.02, s0 + 0.012, t - 0.04), (a + tread, s1 - 0.012, t), wood)
        heap(h, a, a + tread - 0.005, s0 + 0.02, s1 - 0.02, t, 0.12, 0.012, 0.4, coarse=True, seed=k * 0.7)
    end = x1 + (n - 1) * tread
    for y in (s0, s1 - 0.04):  # what carries them
        v = [(x1, y, z - 0.03), (x1, y, z - 0.3), (end, y, -0.1), (end, y, rise - 0.06)]
        w = [(a, b + 0.04, c) for a, b, c in v]
        m.add([*v, *w], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 3, 7, 4), (1, 5, 6, 2), (3, 2, 6, 7)], wood)
        q = y + 0.02
        m.box((end - 0.085, q - 0.045, -0.3), (end + 0.005, q + 0.045, 1.0), wood, skip="b")
        rail(h, [(x1 - 0.05, q, z), (end - 0.04, q, 0.06)], 0.92, kind="wood", tint=(0.42, 0.4, 0.37, 0.2), posts=False, snow=0.06, solid=False)
    if h.fine:
        h.a.solid_box(x0, wall, x1, y1)
        h.a.solid_box(x1, s0, end, s1)


def show(h: House) -> None:
    """A raised ranch of 1974 whose family owns every light the hardware shop ever had, and forgets no bush."""
    m, a = h.m, h.a
    cream, brown = hue("#e8dfc8", "siding"), coat("#5e4035")
    brick = ("brick", PLAIN)
    L, R, D = -7.4, 7.9, 8.2
    low, up = 0.3, 2.4  # the lower storey stands back, the upper juts out over it
    # Roof: five hand's widths over the front, gutters, a chimney up the left gable.
    r = roof(h, L - 0.3, R + 0.3, -0.5, D + 0.5, 5.02, 0.36, walls=(L, R, 0, D), slides=[(5.9, 1.7, 0.55)])
    top = r.front
    # Lower storey: brick, the family room's window on the left, two garage doors on the right.
    with h.wall((L, low, 0), 0, -1.05 - L, -0.3, up, brick):
        den = h.window(2.95, 0.92, 2.1, 1.0, (("slide", 1),), trim=0.06, behind="room")
        h.room("den", 0.2, 6.2, 4.2, -0.02, 2.3, [den], seed=11, name="family", wall="panel", tv="weather", tale="untangle")
        tap(h, 5.7, 0.5)
    with h.wall((-1.05, low, 0), 0, 2.1, -0.3, top, brick):
        h.door(1.05, 1.12, coat("#5a1a16"), style="six", storm=coat("#d9d6cc"), sides=(-1, 1), side=0.26, hall=0.22, knob=1)
        wreath(h, 1.05, 2.68, -0.035, 0.25, lights={"n": 16, "colors": FACTORY})
        lantern(h, 1.05, 3.86, tint=hue("#9a6c28", "metal"), much=0.9)
        number(h, "1624", 0.9, 3.46)
        h.bell(1.95, 2.3)
        door = [(0.02, -0.06, 1.2), (0.02, -0.06, 3.32), (2.08, -0.06, 3.32), (2.08, -0.06, 1.2)]
        garland(h, door, 0.05, tag="door")
        string(h, [(p[0], -0.11, p[2]) for p in door], "c7", 0.3, neat=0.45, way=(0, -0.8, -0.5), tag="door", tail=0.2, slump=0.03, wound=True)
    with h.wall((1.05, low, 0), 0, R - 1.05, -0.3, up, brick):
        for x in (2.1, 5.0):
            h.garage(x, 2.52, cols=4, paint=coat("#cbb892"), windows=True, trim=hue("#e0d6bc"))
        lantern(h, 3.55, 1.75, much=0, tint=BLACK, tall=0.3)
    # The upper storey's underside, its walls, and what faces the porch on either side of the brick.
    for x0, x1 in ((L, -1.05), (1.05, R)):
        m.poly([(x0, 0, up), (x0, low, up), (x1, low, up), (x1, 0, up)], "trim", WHITE)
    m.box((-1.05, 0.0, top - 0.115), (1.05, low, top - 0.015), "trim", WHITE, skip="ktlrf")  # over the door the eave reaches back to the brick
    skin = ("siding", cream)
    with h.wall((L, 0, 0), 0, -1.05 - L, up, top, skin, corners=WHITE, corner_from=up):
        big = h.window(3.0, 3.12, 2.9, 1.42, (("dh", 1), ("fix", 2.1), ("dh", 1)), shutters=brown, behind="room", trim=0.075)
        h.room("living", 0.2, 6.2, 4.2, 2.55, 4.88, [big], seed=3, name="living", detail=4500, layout="window", tv="off", curtains="drapes")
        x0, x1, z0, z1 = 1.46, 4.54, 3.06, 4.62
        string(h, [(x0, -0.05, z0), (x0, -0.05, z1), (x1, -0.05, z1), (x1, -0.05, z0), (x0, -0.05, z0)], "c7", 0.3, neat=0.4, way=(0, -0.7, -0.6), tag="window", sets=1, tail=0.5, slump=0.05)
    with h.wall((1.05, 0, 0), 0, R - 1.05, up, top, skin, corners=WHITE, corner_from=up):
        h.window(2.35, 3.42, 1.28, 1.08, (("slide", 1),), shutters=brown, behind="curtain", much=0.13, look="aside", thing="bear", part="poster", paper="blue", cloth=hue("#c8d0d8", "curtain"))
        h.window(5.15, 3.42, 1.28, 1.08, (("slide", 1),), shutters=brown, behind="curtain", much=0.09, candles=3)
        # A string over the garage doors, held by nails.
        string(h, [(0.55, 0.08, up - 0.022), (6.8, 0.08, up - 0.022)], "c9", 0.38, neat=0.3, tag="garage", tail=0.6, count=15)
    for x, yaw in ((-1.05, 90), (1.05, -90)):
        with h.wall((x, 0 if yaw > 0 else low, 0), yaw, low, up, top, skin):
            pass
    # Sides and back.
    with h.wall((R, 0, 0), 90, D, up, top, skin, tops=r.gable(D), corners=WHITE, corner_from=up):
        h.window(5.4, 3.3, 0.86, 1.3, behind="curtain", much=0.1)
        attic(h, r, D / 2, 0.55, 0.45)
    with h.wall((R, low, 0), 90, D - low, -0.3, up, brick):
        meter(h, 5.6)
        vents(h, 3.4)
        h.window(2.0, 1.25, 0.9, 0.6, (("slide", 1),), behind="shade", much=0.08)
    with h.wall((L, D, 0), -90, D, up, top, skin, tops=r.gable(D, turn=True), corners=WHITE, corner_from=up):
        h.window(2.2, 3.3, 0.86, 1.3, behind="curtain", much=0.1)
    with h.wall((L, D, 0), -90, D - low, -0.3, up, brick):
        pass
    with h.wall((R, D, 0), 180, R - L, -0.3, top, skin, patches=[(0, -0.3, R - L, up, *brick)], corners=WHITE, corner_from=up):
        h.window(2.6, 3.3, 0.9, 1.25, behind="curtain", much=0.1)
        h.window(6.2, 3.55, 1.1, 0.95, behind="curtain", much=0.16, cloth=hue("#e9d9a0", "curtain"))
        h.window(11.8, 3.3, 1.9, 1.3, (("dh", 1), ("dh", 1)), behind="curtain", much=0.08)
        h.door(8.4, 0.02, coat("#aba693"), style="fan", hall=0.1)
        h.window(12.0, 1.0, 1.2, 0.8, (("slide", 1),), behind="dark", much=0)
        lantern(h, 9.15, 1.75, much=0, tint=BLACK, tall=0.28)
        outlet(h, 7.5, 0.5)
    cooler(h, 5.2, D + 0.75)
    pipe(h, r, 2.6, 5.6)
    pipe(h, r, -2.2, 5.3, 0.5, 0.065, cap=True)
    pipe(h, r, 4.6, 5.0, 0.12, 0.11, cap=True, warm=False)
    chimney(h, L - 0.62, L + 0.02, 3.2, 4.7, -0.3, 7.55, flues=1, smoke=True)
    a.solid_box(L - 0.62, 3.2, L, 4.7) if h.fine else None
    for x in (L + 0.12, R - 0.12):
        downspout(h, x, -0.56, 4.92, 0.0, step=(up - 0.02, low))
        drain(h, r, x)
    icicles(h, [(4.9, 6.9), (-1.6, -0.9)], -0.61, 4.93, "a", 0.28)
    string(h, eave(r, L - 0.25, R + 0.25), "c9", 0.38, neat=0.3, count=39, tag="eave", tail=0.55)
    # Steps up to the landing between the floors.
    noses = stoop(h, -1.0, 1.0, low, 1.05, 1.1, 6, 0.27)
    foot = noses[-1]
    for x in (-0.93, 0.93):
        rail(h, [(x, low - 0.04, 1.1), (x, noses[0][0] + 0.04, 1.1), (x, foot[0] + 0.1, foot[1])])
        spiral(h, (x, noses[0][0] + 0.04, 1.96), (x, foot[0] + 0.1, foot[1] + 0.86), 0.045, 0.14, space=0.075, colors=FACTORY, tag=f"{x}")
        spiral(h, (x, low - 0.04, 1.96), (x, noses[0][0] + 0.04, 1.96), 0.045, 0.14, space=0.075, colors=FACTORY, tag=f"up{x}")
    # Where it all comes from: a box on either side of the steps, one under the gutter's end.
    mains(h, (L - 0.25, r.y0 - 0.18, r.z - 0.115), L + 0.22, r.z - 0.145, 0, 0.5, step=(up, low))
    feed(h, [(L + 1.46, -0.05, 3.06), (L + 1.46, -0.008, 2.96), (L + 1.46, -0.008, 2.46), (L + 0.222, -0.009, 2.45)])
    feed(h, [(-0.975, low - 0.04, 1.96), (-0.99, low - 0.008, 1.9), (-0.99, low - 0.008, 1.17), (-1.2, low - 0.008, 1.13), *down(h, -1.2, low, 0.62)], r=0.003)
    feed(h, [(-1.03, low - 0.11, 1.2), (-1.05, low - 0.012, 1.15), (-1.18, low - 0.011, 1.135)])
    feed(h, [(0.885, low - 0.04, 1.96), (0.96, low - 0.008, 1.9), (0.96, low - 0.008, 1.17), (1.2, low - 0.008, 1.13), *down(h, 1.2, low, 0.62)], r=0.003)
    feed(h, [(1.6, 0.08, up - 0.022), (1.6, 0.16, up - 0.008), (1.4, low - 0.008, up - 0.012), (1.4, low - 0.008, 0.98), (1.2, low - 0.008, 0.92)])
    # Green things. A gap stays open in front of the family room's window.
    bush(h, -8.05, -0.55, 1.35, 1.25, 2.35, 1.75, lights={"kind": "mini", "n": 100, "space": 0.13, "spread": 130, "high": 78, "colors": FACTORY}, seed=1, free=True)
    bush(h, -6.35, -0.4, 1.35, 1.05, 1.0, 2.6, lights={"n": 21, "low": -5}, seed=2)
    bush(h, -2.5, -0.42, 1.25, 1.1, 1.05, 2.5, lights={"n": 19, "low": -5}, seed=3)
    bush(h, -1.52, -0.75, 0.85, 0.8, 0.72, 2.3, lights={"n": 9, "low": 0, "kind": "c7"}, seed=4)
    bush(h, 1.42, -0.35, 0.72, 0.75, 0.95, 2.3, lights={"n": 11, "low": 0}, seed=5)
    bush(h, 8.45, 0.35, 1.05, 1.0, 1.25, 2.3, lights={"n": 14, "low": 0, "spread": 120}, seed=6, free=True)
    cord(h, [(-1.2, low - 0.1, 0.61), (-1.21, low - 0.15, 0.5), (-1.27, 0.08, 0.2), (-1.5, -0.35, 0.03), (-2.4, -1.1, 0.012), (-4.2, -1.25, 0.012), (-6.0, -1.15, 0.012), (-7.5, -1.4, 0.012)], lie=0.17)
    if h.fine:
        a.solid_box(L, low, R, D)
        a.sound("tv", (-4.4, low + 0.4, 1.0))
        a.sound("music", (-4.4, 0.4, 3.6))


def _out_of_the_rooms(m: Mesh, first: int, x: float, z: float) -> None:
    """Of the faces from `first` on, takes away whatever lies left of x and lower than z: cut, not dropped, so that what is beyond stays as it was."""
    v = np.vstack(m.verts)

    def cut(q: np.ndarray, d: np.ndarray, keep: float) -> np.ndarray:
        """The part of a face's corners (whatever they carry with them) on the side of d where it has the sign of `keep`."""
        out, d = [], d * keep
        for i in range(len(q)):
            j = (i + 1) % len(q)
            if d[i] >= 0:
                out.append(q[i])
            if d[i] * d[j] < 0:
                out.append(q[i] + (q[j] - q[i]) * d[i] / (d[i] - d[j]))
        return np.array(out).reshape(-1, q.shape[1])

    rows = list(zip(m.faces[first:], m.uvs[first:], m.mats[first:], m.tints[first:], m.smooth[first:], strict=True))
    for part in (m.faces, m.uvs, m.mats, m.tints, m.smooth):
        del part[first:]
    for f, uv, stuff, tint, smooth in rows:
        p = v[list(f)]
        if (p[:, 0] >= x).all() or (p[:, 2] >= z).all():
            m.faces.append(f), m.uvs.append(uv), m.mats.append(stuff), m.tints.append(tint), m.smooth.append(smooth)
            continue
        q = np.hstack([p, uv, tint])
        left = cut(q, q[:, 0] - x, -1)
        for bit in (cut(q, q[:, 0] - x, 1), cut(left, left[:, 2] - z, 1) if len(left) > 2 else left):
            if len(bit) > 2:
                m.verts.append(bit[:, :3])
                m.faces.append(tuple(range(m.count, m.count + len(bit))))
                m.count += len(bit)
                m.uvs.append(bit[:, 3:5]), m.tints.append(bit[:, 5:]), m.mats.append(stuff), m.smooth.append(smooth)


def couple(h: House) -> None:
    """Built and trimmed by an old couple in 1958: red, green, red, green, with a ruler. Two who have been married since June live in it now, and hung the lights as his sheet said.
    Below the roof only the outside: what stands behind the windows and the open door is `couple_in`, built by tools/couple/, whose coplan.py holds the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -9.4, 6.9, 7.8, 0.52
    r = roof(h, L - 0.6, R + 0.6, -0.6, D + 0.6, 3.12, 0.3, hips=(True, True), walls=(L, R, 0, D))
    first = len(m.faces)
    c = roof(h, R - 1.2, 10.35, 0.5, 6.9, 2.92, 0.24, hips=(False, True), walls=(R, 10.2, 0.62, 6.8), rakes=(False, False), gutters=[(R + 0.62, 10.35)], frieze=0)
    _out_of_the_rooms(m, first, R - 0.09, floor + 2.44 + 0.03)  # it begins under the other roof, and its eaves came through the ceilings
    top = r.front
    r.clear = 0.09  # the carport's snow stays out from under this roof altogether: it lay a finger below the ceilings
    white, iron = coat("#e4e0d4"), hue("#d6d3c8", "metal")

    def bare(*where: float, **more: object) -> Rect:
        """A window with nothing of ours behind it. It counts as the others do."""
        h.windows += 1
        return h.window(*where, sill_of=TAN, behind="room", **more)  # type: ignore[arg-type]

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, TAN):
        bare(2.35, floor + 0.78, 1.12, 1.35, grid=(1, 1), shutters=white)
        bare(6.1, floor + 0.78, 1.12, 1.35, grid=(1, 1), shutters=white)
        # The front door stands open: a frame, a sill, and the hole.
        way = (9.4 - 0.455, floor, 9.4 + 0.455, floor + 2.05)
        h.way(way)
        ring(m, way, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((way[0], -0.04, floor - 0.03), (way[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        lantern(h, 10.22, floor + 1.62, much=0.75, tint=BLACK)
        number(h, "1608", 10.12, floor + 1.98, 0.085)
        h.bell(9.02 - 0.2, floor + 1.15)
        bay(h, 13.45, 1.75, 0.8, floor + 0.55, 1.45, TAN, TAN)
        h.strings = 260  # what hung inside went in with it; the strings outside keep their numbers
    for x0, y0, yaw, w in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, top, TAN):
            if yaw == 90:
                h.door(5.4, floor + 0.02, coat("#6a4a2c"), style="lights", storm=coat("#e2dfd6"), hall=0.0)
                bare(2.2, floor + 1.15, 0.9, 0.85)
            elif yaw == -90:
                bare(5.6, floor + 0.9, 0.9, 1.2)
                meter(h, 2.6)
            else:
                bare(3.2, floor + 1.1, 1.1, 0.95)
                way_out(h, 5.6, floor)
                bare(8.6, floor + 0.9, 1.1, 1.2)
                bare(12.8, floor + 0.9, 1.1, 1.2)
                vents(h, 10.4, 0.45)
    back_stoop(h, R - 6.2, R - 5.0, D, floor, 2, used=True)
    stoop(h, R, R + 0.95, 5.9, 1.0, floor, 3, 0.25, mat="concrete", closed=True)
    # The carport stands on wrought iron.
    m.box((10.0, 0.68, 2.62), (10.12, 6.75, 2.86), "trim", WHITE)
    for y in (0.68, 6.63):
        m.box((R, y, 2.62), (10.0, y + 0.12, 2.86), "trim", WHITE, skip="r")
    m.poly([(R, 6.8, 2.8), (10.12, 6.8, 2.8), (10.12, 0.7, 2.8), (R, 0.7, 2.8)], "trim", WHITE)
    for y in (0.75, 3.7, 6.65):
        iron_post(h, 10.06, y, -0.1, 2.62, turn=90, tint=iron)
        if h.fine:
            a.solid_circle((10.06, y), 0.14)
    noses = stoop(h, -1.2, 1.2, 0, 1.35, floor, 3, 0.3, mat="brick_tan", snow=0.05, solid=False)  # one walks up it
    # The storm door, held back on its chain; the wreath hangs on the brown door behind it, which stands open into the room (tools/couple/cowalls.py, `leaf`).
    storm = coat("#e2dfd6")
    with h.at((-0.44, -0.03, 0), -97):
        z0, z1, mid, wide = floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.3)):
            m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
        if h.fine:
            for u, v in ((z0 + 0.3, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
            catch(h, wide - 0.033, -0.012, floor + 1.0)
            with h.at((wide - 0.033, 0.012, 0), 180):
                catch(h, 0, 0, floor + 1.0)
            a.solid_box(0, -0.03, wide, 0.03)
    with h.at((-0.433, 0.158, 0), 97), h.at((0.44, -0.0175, 0)):
        n, h.strings = h.strings, 0
        wreath(h, 0, floor + 1.42, -0.02, 0.21)
        h.strings = n
    mat(h, 0, -0.35, floor + 0.03, tint=hue("#3c4a30", "wool"), under=True)
    for x in (-1.12, 1.12):
        iron_post(h, x, -0.5, floor, 2.98, tint=iron)
        rail(h, [(x, -0.5, floor), (x, noses[0][0] + 0.05, floor), (x, noses[-1][0] + 0.05, noses[-1][1])], 0.8, tint=iron)
    string(h, eave(r, L - 0.5, R + 0.52), "c7", EAVE, ("red", "green"), neat=1, wrong=0, dead=0, tag="eave", tail=0)
    string(h, eave(c, R + 0.75, 10.3), "c7", EAVE, ("red", "green"), neat=1, wrong=0, dead=0, tag="port", tail=0)
    y, z = r.y0 - 0.18, r.z - 0.115
    mains(h, (L - 0.5, y, z), L + 0.22, r.z - 0.145, 0, 0.62)
    # The carport's hang on the end of the others, by a lead round the corner of the gutter.
    feed(h, [(R + 0.52, y, z), (R + 0.78, y, z), (R + 0.785, c.y0 - 0.3, z), (R + 0.785, c.y0 - 0.185, c.z - 0.115), (R + 0.75, c.y0 - 0.18, c.z - 0.115)])
    for k, (x, w, t) in enumerate(((-8.72, 1.0, 0.95), (-7.7, 0.95, 0.75), (-5.2, 1.0, 0.9), (-2.2, 1.1, 0.85), (1.85, 0.85, 0.75))):
        bush(h, x, -0.62, w, w * 0.95, t, 2.3, seed=k, shoots=0.8)
    bush(h, 6.45, -0.6, 0.95, 0.9, 0.85, 2.3, seed=9, shoots=0.8)
    chimney(h, R - 1.6, R - 0.8, 4.0, 4.8, 3.8, 5.7, "brick_tan", smoke=True)
    pipe(h, r, -4.0, 5.2)
    pipe(h, r, 1.6, 5.4, 0.3, 0.06, cap=True)
    downspout(h, L + 0.1, -0.66, 3.02, 0.0)
    for x in (L + 0.1, R - 0.1):
        drain(h, r, x)
    if h.fine:
        for z, y0, y1 in ((floor, -1.35, 0.0), (floor * 2 / 3, -1.65, -1.35), (floor / 3, -1.95, -1.65)):
            a.floor([(-1.2, y0), (1.2, y0), (1.2, y1), (-1.2, y1)], z + 0.02, "snow")


def icicles_house(h: House) -> None:
    """Built in 1999, everything in it new, down to the lights: every eave has them, and half a gable has already gone out."""
    m, a = h.m, h.a
    L, R, D, floor = -7.0, 4.6, 8.4, 0.5
    vinyl = ("siding", hue("#cdbd9e", "siding"))
    maroon = coat("#63383a")
    r = roof(h, L - 0.3, R + 0.3, -0.35, D + 0.35, 5.95, 0.62, walls=(L, R, 0, D), gutters=[(L - 0.3, -2.25), (2.25, R + 0.3)])
    top = r.front
    g = gable_front(h, -2.2, 2.2, -0.85, 4.2, 5.95, 0.92, (-1.9, 1.9, -0.55, 4), gutters=(False, False), rakes=(True, False), clear=0.04)
    g.walls = (-0.95, *g.walls[1:])
    p = roof(h, R - 0.05, 10.3, -1.35, 5.6, 3.02, 0.5, walls=(R, 10.05, -1.0, 5.3))
    # Brick to the first floor's ceiling, vinyl above, and the brick stops dead at the corner.
    band = 3.1
    with h.wall((L, 0, 0), 0, 5.1, -0.3, top, vinyl, patches=[(0, -0.3, 5.1, band, *BRICK)], corners=WHITE, corner_from=band, ends="l"):
        w = h.window(2.55, floor + 0.55, 2.0, 1.6, DH2, (3, 2), shutters=maroon, louvre=False, behind="room")
        h.room("living", 0.2, 4.9, 4.4, floor, floor + 2.44, [w], preset="elm", name="living", tv="static", tale="matching", without=("coffee", "photos", "cards"), paper=0)
        t = h.window(2.55, 3.45 + 0.7, 1.75, 1.35, DH2, (3, 2), shutters=maroon, louvre=False, behind="room")
        h.room("teen", 0.3, 4.35, 3.3, 3.3, 5.72, [t], seed=92, name="teen", far=2200)
        h.ledge(0, 5.1, band)
    with h.wall((1.9, 0, 0), 0, R - 1.9, -0.3, top, vinyl, patches=[(0, -0.3, R - 1.9, band, *BRICK)], corners=WHITE, corner_from=band, ends="r"):
        h.window(1.35, floor + 0.55, 1.25, 1.6, DH2, (2, 2), behind="tied", much=0.11, high=0.35)
        h.window(1.35, 3.45 + 0.7, 1.5, 1.35, DH2, (3, 2), shutters=maroon, louvre=False, shutter=0.28, behind="curtain", much=0.08)
        h.ledge(0, R - 1.9, band)
    with h.wall((-1.9, -0.55, 0), 0, 3.8, -0.3, 6, BRICK, tops=peak(g, 3.8)):
        h.door(1.9, floor + 0.02, coat("#4c1218"), sides=(-1, 1), side=0.34, trim=0.11, hall=0.3)
        wreath(h, 1.9, floor + 1.55, 0.02, 0.25, lights={"n": 18, "colors": ("white",)})
        h.bell(2.96, floor + 1.15)
        for x in (0.62, 3.18):
            lantern(h, x, floor + 1.75, much=0.7, tint=hue("#8a6a30", "metal"))
        h.window(1.9, 3.35, 1.7, 2.15, (("fix", 1),), (4, 3), trim=0.09, arch=True, fill=BRICK, behind="room")
        h.room("foyer", 0.15, 3.65, 4.0, floor, 5.6, [(1.05, 3.35, 2.75, 5.5)], seed=93, name="foyer", landing=2.72, far=2200)
        for s in (-1, 1):  # soldier course over the arch: a keystone will do
            m.box((1.9 + s * 0.005 - 0.08 if s < 0 else 1.905, -0.05, 5.52), (1.895 if s < 0 else 1.985, 0, 5.8), "concrete", skip="k")
    for x, yaw, y in ((-1.9, -90, 0), (1.9, 90, -0.55)):
        with h.wall((x, y, 0), yaw, 0.55, -0.3, 6.1, BRICK):
            pass
    # Garage: a step forward, 32 pressed panels.
    with h.wall((R, -1.0, 0), 0, 10.05 - R, -0.3, p.front, vinyl, patches=[(0, -0.3, 5.45, 2.35, *BRICK)], corners=WHITE, corner_from=2.35):
        h.garage(7.4 - R, 4.88, 2.13, cols=8, paint=coat("#d9d2c0"))
        lantern(h, 0.16, 1.75, much=0, tint=BLACK, tall=0.3)  # to the right of the door there is no room for a second
    with h.wall((R, 0, 0), -90, 1.0, -0.3, 3, BRICK, tops=p.gable(1.0, -1.0, turn=True)):
        outlet(h, 0.5, 0.4)
    with h.wall((10.05, -1.0, 0), 90, 6.3, -0.3, 3, vinyl, tops=p.gable(6.3, -1.0), corners=WHITE):
        meter(h, 4.0)
        tap(h, 1.2)
        attic(h, p, 3.125, 0.45, 0.5)
        h.quoin("l", 2.35, BRICK, 6.3)
    with h.wall((10.05, 5.3, 0), 180, 10.05 - R, -0.3, p.front, vinyl, corners=WHITE, ends="l"):
        h.door(3.6, 0.05, coat("#d8d4c8"), style="six", hall=0)
    with h.wall((R, 0, 0), 90, D, -0.3, top, vinyl, tops=r.gable(D), corners=WHITE):
        h.window(6.9, 4.2, 0.9, 1.3, behind="curtain", much=0.08)
        attic(h, r, D / 2)
    with h.wall((L, D, 0), -90, D, -0.3, top, vinyl, tops=r.gable(D, turn=True), corners=WHITE):
        h.window(2.2, 4.2, 0.9, 1.3, behind="curtain", much=0.1)
        vents(h, 1.4)
        h.quoin("r", band, BRICK, D)
    with h.wall((R, D, 0), 180, R - L, -0.3, top, vinyl, corners=WHITE):
        h.window(2.0, floor + 0.9, 1.5, 1.1, DH2, behind="curtain", much=0.1, cloth=hue("#f0e0b0", "curtain"))
        h.door(5.2, floor + 0.02, coat("#d8d4c8"), style="fan", hall=0.12)
        h.window(8.6, floor + 0.6, 1.9, 1.5, DH2, behind="curtain", much=0.05)
        for x in (2.2, 5.8, 9.2):
            h.window(x, 4.2, 1.2, 1.3, behind="curtain", much=0.1 if x < 3 else 0.07 if x > 9 else 0)
    back_stoop(h, R - 5.9, R - 4.5, D, floor, 3)
    cooler(h, -4.4, D + 0.8)
    stoop(h, -1.0, 1.0, -0.55, 0.9, floor, 3, 0.3)
    mat(h, 0, -0.95, floor + 0.03)
    # White cord on every eave, bought in one go; what is dead stays up.
    icicle_lights(h, eave(r, L - 0.25, -2.3), 0.2, dead=[(3.55, 4.35)], tag="left")
    icicle_lights(h, rake_line(g, -2.2, 2.2, -0.91, 0.08), 0.19, dead=[(4.1, 5.05)], tag="gable", tail=0)
    icicle_lights(h, eave(r, 2.3, R + 0.2), 0.2, tag="right", tail=0)
    icicle_lights(h, eave(p, R + 0.1, 10.25), 0.2, dead=[(0.9, 1.45), (4.3, 5.2)], tag="garage")
    y, z = r.y0 - 0.18, r.z - 0.115
    mains(h, (L - 0.25, y, z), L + 0.22, r.z - 0.145, 0, 0.5, tint=WHITE_WIRE)
    for s in (-1, 1):  # over the gable from one eave to the other
        feed(h, [(s * 2.3, y, z), (s * 2.25, -0.75, 5.86), (s * 2.2, -0.955, 5.87)], WHITE_WIRE, 0.003)
    feed(h, [(R + 0.1, p.y0 - 0.18, p.z - 0.115), (R + 0.08, -1.2, 2.868), (R - 0.02, -1.02, 2.866), (R - 0.02, -0.9, 2.84), (R - 0.008, -0.5, 2.76), (R - 0.008, -0.5, 0.62), (R - 0.06, -0.5, 0.5), (R - 0.13, -0.5, 0.43), (R - 0.1, -0.5, 0.395)], WHITE_WIRE, 0.003)
    for k, (x0, x1) in enumerate(((-6.6, -1.3), (1.3, 4.3))):  # big bulbs on stakes along the bed
        feed(h, [(x0, -1.35, 0.075), (x0 - 0.07, -1.2, 0.03), (x0 - 0.09, -0.95, -0.12)])
        string(h, [(x0, -1.35, 0.075), ((x0 + x1) / 2, -1.5, 0.07), (x1, -1.35, 0.075)], "c9", 0.6, neat=0.7, way=(0, 0, 1), tag=f"bed{k}", slump=0.02, tail=0, wrong=0.05)
    mini = {"kind": "mini", "space": 0.12, "colors": ("white",), "n": 32, "wrong": 0}
    bush(h, -6.2, -0.55, 1.05, 0.95, 0.85, 3, seed=1)
    bush(h, -4.95, -0.55, 1.3, 0.95, 0.6, 3.5, seed=2)
    bush(h, -2.55, -0.62, 1.15, 1.0, 1.05, 2.8, lights=mini, seed=3)
    bush(h, 1.62, -1.0, 0.95, 0.9, 1.0, 2.8, lights=mini, seed=4)
    bush(h, 3.2, -0.55, 1.4, 0.95, 0.6, 3.5, seed=5)
    m.box((L - 0.6, 3.4, -0.3), (L, 4.7, 8.6), *vinyl, skip="rbt")  # a flue in a vinyl box
    m.box((L - 0.66, 3.34, 8.6), (L + 0.06, 4.76, 8.68), "metal", hue("#8d8f90", "metal"))
    heap(h, L - 0.66, L + 0.06, 3.34, 4.76, 8.68, 0.12, 0.02, 0.2, warm=[(L - 0.3, 4.05, 0.17)])
    m.lathe([(0.11, 0), (0.11, 0.3), (0.17, 0.32), (0.17, 0.4), (0, 0.44)], "metal", 10 if h.fine else 5, (L - 0.3, 4.05, 8.68), hue("#77797a", "metal"))
    pipe(h, r, -4.0, 5.6)
    pipe(h, r, 3.2, 5.4, 0.45, 0.06, cap=True)
    dish(h, (8.6, 3.2, float(p.deck(8.6, 3.2))))
    downspout(h, L + 0.1, -0.41, 5.85, 0.0)
    downspout(h, 9.997, -1.41, 2.92, -1.0)
    drain(h, r, L + 0.1)
    drain(h, r, R - 0.1)
    drain(h, p, 9.93)
    if h.fine:
        a.solid_box(L, 0, R, D)
        a.solid_box(-1.9, -0.55, 1.9, 0)
        a.solid_box(R, -1.0, 10.05, 5.3)
        a.solid_box(L - 0.6, 3.4, L, 4.7)
        a.sound("music", (-4.4, 0.8, 1.6))


def dark(h: House) -> None:
    """Nobody has been here for days. Blinds down, the steps under all the snow there has been, a storm door that never quite shuts, and behind it one that did not catch.
    Below the roof only the outside: what stands behind the windows and the open door is `dark_in`, built by tools/dark/, whose daplan.py holds the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -7.0, 7.9, 7.4, 0.42
    old = ("siding_wide", hue("#a0a298", "siding_wide", 0.5))
    trim = hue("#cfccc0", wear=0.5)
    shut = coat("#55675f")
    r = roof(h, L - 0.3, R + 0.3, -0.55, D + 0.5, 2.98, 0.32, walls=(L, R, 0, D), trim=trim, thick=SNOW * 1.15, slides=[(-5.2, 1.1, 0.45)])
    top = r.front
    base = [(0, -0.3, R - L, 0.36, "concrete", PLAIN)]
    with h.wall((L, 0, 0), 0, R - L, -0.3, top, old, patches=base, corners=trim):
        h.window(1.55, floor + 0.95, 1.35, 1.0, SLIDE, tint=trim, shutters=shut, behind="room")
        h.window(4.35, floor + 0.55, 2.2, 1.4, PICTURE, tint=trim, shutters=shut, behind="room")
        way = (7.0 - 0.455, floor, 7.0 + 0.455, floor + 2.05)
        h.way(way)
        ring(m, way, 0.09, -0.03, 0.0, "trim", trim, inner=0.09, grow=True)
        m.box((way[0], -0.055, floor - 0.03), (way[2], 0.09, floor + 0.012), "trim", hue("#c4bfb2", "trim"), skip="kb")
        lantern(h, 7.75, floor + 1.6, much=0, tint=BLACK)
        newspaper_box(h, 7.82, floor + 0.95)
        h.window(9.75, floor + 1.05, 1.1, 0.95, SLIDE, tint=trim, behind="room")
        # The garage door's four small panes are glass here, as h.garage has them painted: the shop behind it lives on what they let in.
        gx, gw, gz, gt, paint = 6.2 - L, 2.74, -0.12, 2.13 / 4, coat("#c4c1b2")
        h.holes.append((gx - gw / 2, gz, gx + gw / 2, gz + 4 * gt))
        ring(m, h.holes[-1], 0.1, -0.025, 0.0, "trim", trim, inner=0.12, grow=True)
        for j in range(4):
            c = gw / 4
            cells = [(gx - gw / 2 + i * c + 0.05, gz + j * gt + 0.085, gx - gw / 2 + (i + 1) * c - 0.05, gz + (j + 1) * gt - 0.085) for i in range(4)]
            low = gz + j * gt + (0.004 if h.fine else 0)
            if j != 2:
                h.slab((gx - gw / 2, low, gx + gw / 2, gz + (j + 1) * gt), 0.09, cells, *paint)
            else:
                lay(m, low, [(gx - gw / 2, gz + 3 * gt), (gx + gw / 2, gz + 3 * gt)], cells, [(-1e9, -1e9, 1e9, 1e9, *paint)], y=0.09)
                for q in cells:
                    ring(m, q, 0.02, 0.078, 0.09, *paint, inner=0.1, grow=True)
                    if h.fine:
                        a.pane.poly([(q[0], 0.1, q[1]), (q[2], 0.1, q[1]), (q[2], 0.1, q[3]), (q[0], 0.1, q[3])], "glass_dark")
            if h.fine and j:
                m.poly([(gx - gw / 2, 0.102, low - 0.008), (gx + gw / 2, 0.102, low - 0.008), (gx + gw / 2, 0.09, low), (gx - gw / 2, 0.09, low)], "rubber")
        m.box((gx - gw / 2, 0.08, gz - 0.03), (gx + gw / 2, 0.11, gz + 0.02), "rubber", skip="kblr")
        if h.fine:
            m.box((gx - 0.06, 0.05, gz + gt + 0.1), (gx + 0.06, 0.06, gz + gt + 0.125), "metal", BLACK)
            for k in (-0.05, 0.05):
                m.box((gx + k - 0.008, 0.055, gz + gt + 0.1), (gx + k + 0.008, 0.09, gz + gt + 0.125), "metal", BLACK, skip="kf")
        number(h, "1532", 7.6, floor + 1.95, 0.09, tint=BLACK)
        h.bell(7.585, floor + 1.18)
    with h.wall((R, 0, 0), 90, D, -0.3, top, old, tops=r.gable(D), corners=trim):
        meter(h, 3.0)
        attic(h, r, D / 2 + 0.025, 0.55, 0.42)
        h.window(5.5, 1.4, 0.8, 0.7, SLIDE, tint=trim, behind="room")
    with h.wall((L, D, 0), -90, D, -0.3, top, old, tops=r.gable(D, turn=True), corners=trim):
        h.window(3.2, floor + 0.95, 0.9, 1.2, tint=trim, behind="room")
        attic(h, r, D / 2 - 0.025, 0.55, 0.42)
    with h.wall((R, D, 0), 180, R - L, -0.3, top, old, patches=base, corners=trim):
        way_out(h, 6.4, floor, trim)
        for x in (4.2, 9.6, 13.0):  # the back room's, bare; the bath's; the bedroom's
            h.window(x, floor + 0.95, 1.1, 1.0, SLIDE, tint=trim, behind="room")
        vents(h, 11.0, 0.5, sound=False)
        tap(h, 8.0)
    back_stoop(h, R - 7.0, R - 5.8, D, floor, 2, used=True)
    stoop(h, -0.85, 0.85, 0, 1.2, floor, 3, 0.29, mat="concrete", snow=0.14, solid=False)  # one walks up it
    # The storm door, blown back as far as its chain goes and held there by the snow
    storm = coat("#a8a59a")
    with h.at((0.44, -0.03, 0), -76):
        z0, z1, mid, wide = floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.38)):
            m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
        if h.fine:
            for u, v in ((z0 + 0.38, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
            for y in (-0.05, 0.012):
                m.box((wide - 0.047, y, floor + 0.93), (wide - 0.023, y + 0.038, floor + 1.07), "metal", BLACK)
            a.solid_box(0, -0.03, wide, 0.03)
    rail(h, [(-0.8, -0.05, floor), (-0.8, -1.15, floor), (-0.8, -1.7, 0.14)], snow=0.07)
    for k, (x, w, t) in enumerate(((-5.45, 1.5, 1.35), (-3.9, 1.2, 0.95), (-1.65, 1.15, 1.15), (2.75, 1.7, 1.2))):  # not clipped since two summers
        bush(h, x, -0.7, w, w * 0.85, t, 2.0, snow=0.1, cover=0.12, seed=20 + k, shoots=1.6)
    icicles(h, [(-6.3, -3.6), (-0.9, 1.2), (3.4, 4.8), (6.6, 7.8)], -0.665, 2.89, "a", 0.42, 0.1)
    antenna(h, (3.0, D / 2, r.ridge))
    pipe(h, r, -2.0, 4.9, warm=False)
    pipe(h, r, 1.0, 4.6, 0.4, 0.06, cap=True, warm=False)
    chimney(h, -0.4, 0.3, 4.95, 5.65, 3.6, 4.95, "brick_old")  # over the boiler, behind the shut door at the hall's end
    downspout(h, R - 0.1, -0.61, 2.88, 0.0, tint=trim)
    for x in (L + 0.1, R - 0.1):
        drain(h, r, x, tint=trim)
    if h.fine:
        for z, y0, y1 in ((floor, -1.2, 0.0), (floor * 2 / 3, -1.49, -1.2), (floor / 3, -1.78, -1.49)):
            a.floor([(-0.85, y0), (0.85, y0), (0.85, y1), (-0.85, y1)], z + 0.09, "snow")
        a.sound("creak", (0, -0.1, 1.3))


WINDOW = 3 / 255
"""How bright the round window is from the garden: a strength is kept in eight bits, so the colour carries what is more and less."""


def porthole(h: House, x: float, z: float, r: float) -> None:
    """A small round window, its corners filled up in the colour of the boards, a ring round it, two thin bars. Counted from the garden it is one more than one finds within."""
    import numpy as np

    m, n = h.m, 40 if h.fine else 14
    q = r + 0.03
    h.holes.append((x - q, z - q, x + q, z + q))
    t = np.arange(n + 1) / n * 2 * math.pi
    circle = lambda k, y: np.c_[x + k * np.cos(t), np.full(n + 1, y), z + k * np.sin(t)]
    square = np.c_[x + q * np.clip(np.cos(t) * 1.4143, -1, 1), np.full(n + 1, -0.002), z + q * np.clip(np.sin(t) * 1.4143, -1, 1)]
    prof = ((0.075, 0.0), (0.075, -0.030), (0.066, -0.038), (0.012, -0.038), (0.0, -0.030), (0.0, 0.032), (-0.020, 0.034), (-0.024, 0.045))
    v = np.vstack([circle(r + d, y) for d, y in prof])
    m.add(v, [(i * (n + 1) + k, i * (n + 1) + k + 1, (i + 1) * (n + 1) + k + 1, (i + 1) * (n + 1) + k) for i in range(len(prof) - 1) for k in range(n)], "trim", WHITE)
    m.add(np.vstack([square, circle(r + 0.01, -0.002)]), [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)], "trim", hue("#afbcc3", "trim"))
    for b in ((x - 0.008, z - r, x + 0.008, z + r), (x - r, z - 0.008, x + r, z + 0.008)):
        m.box((b[0], 0.034, b[1]), (b[2], 0.046, b[3]), "trim", WHITE, skip="k")
    # What burns behind it: the room within is lit by one small lamp on a desk under it, and from the garden, looking up, one saw its dark ceiling only. Drawn on the outside alone; whoever is in there looks through it.
    v = np.vstack([circle(k * r, 0.050)[:-1] for k in (1.0, 0.72, 0.4)] + [np.array([(x, 0.050, z)])])
    tint = np.array([(0.95 * k, 0.45 * k, 0.12 * k, WINDOW) for k in 1 - 0.38 * np.clip(np.hypot(v[:, 0] - x - 0.05, v[:, 2] - z + 0.07) / (1.3 * r), 0, 1)])
    m.add(v, [*((i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(2) for k in range(n)), *((2 * n + k, 2 * n + (k + 1) % n, 3 * n) for k in range(n))], "lit", tint, smooth=True)
    if h.fine:
        h.a.pane.poly(circle(r - 0.02, 0.040)[:-1], "glass_dark")
        h.snow_bar([(x + (r + 0.045) * math.cos(k), -0.018, z + (r + 0.045) * math.sin(k)) for k in np.linspace(0.68 * math.pi, 0.32 * math.pi, 7)], 0.04, 0.03, 0.07, "porthole")


def candles(h: House) -> None:
    """Pale blue, five windows wide. Somebody goes round at dusk and turns each candle in its socket until it lights; the porch rail is the only other extravagance.
    Only the outside where one can walk in: what stands behind the windows of the ground floor, the open doors and four windows of the upper row is `candles_in`, built by tools/candles/, whose caplan.py holds the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -6.4, 6.6, 8.0, 0.75
    blue = ("siding", hue("#afbcc3", "siding"))
    navy = coat("#3d4f66")
    r = roof(h, L - 0.2, R + 0.2, -0.32, D + 0.32, 6.08, 0.52, walls=(L, R, 0, D), fascia=0.19)
    top = r.front
    g = roof(h, R - 0.05, 10.3, 1.1, 7.8, 3.0, 0.52, walls=(R, 10.1, 1.4, 7.5))
    shed_porch(h, -4.15, 4.15, -2.0, 0, 3.55, 0.21, thick=0.15, gutters=[(-4.15, -1.6), (1.6, 4.15)])
    n = gable_front(h, -1.6, 1.6, -2.3, -0.2, 3.56, 0.34, (-1.35, 1.35, -2.02, -0.3), gutters=(False, False), rakes=(True, False), thick=0.14, frieze=0, clear=0.04)
    n.walls = (-2.5, *n.walls[1:])  # no snow of the porch's own before it
    xs = (1.35, 3.85, 6.5, 9.15, 11.65)
    lace = hue("#f2ead6", "curtain")

    def bare(*where: float, **more: object) -> None:
        """A window with a room of `candles_in` behind it. It counts as the others do."""
        h.window(*where, behind="room", **more)  # type: ignore[arg-type]
        h.windows += 1

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, blue, patches=[(0, -0.3, R - L, 0.42, *OLD)], corners=WHITE, corner_from=0.42):
        for x in xs[:2]:
            h.window(x, floor + 0.62, 0.92, 1.52, grid=(3, 2), trim=0.085, shutters=navy, behind="room")
        for x in xs[3:]:
            bare(x, floor + 0.62, 0.92, 1.52, grid=(3, 2), trim=0.085, shutters=navy)
        for x in xs[:4]:
            bare(x, 4.22, 0.86, 1.4, grid=(3, 2), trim=0.085, shutters=navy)
        h.strings = 178  # the candles went in with their rooms; the strings outside keep their numbers
        h.window(xs[4], 4.22, 0.86, 1.4, grid=(3, 2), trim=0.085, shutters=navy, behind="tied", much=0.08, candles=1, cloth=lace, part="tiles", thing=None)
        # The front door stands open: one frame round it and its two side lights, a sill, the hole.
        z0, z1 = floor + 0.02, floor + 2.05
        whole, way = (6.4 - 0.805, z0, 6.4 + 0.805, z1), (6.4 - 0.455, floor, 6.4 + 0.455, z1)
        h.way((way[0], z0, way[2], z1))
        ring(m, whole, 0.12, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        if h.fine:
            from shell import nosed

            nosed(m, (whole[0] - 0.135, -0.05, z1 + 0.12), (whole[2] + 0.135, 0.0, z1 + 0.142), "trim", WHITE, 0.006)
        for s in (-1, 1):
            c0, c1 = sorted((6.4 + s * 0.505, 6.4 + s * 0.805))
            p0, p1 = sorted((6.4 + s * 0.455, 6.4 + s * 0.505))
            h.holes.append((c0, z0, c1, z1))
            m.box((p0, 0.0, z0), (p1, 0.09, z1), "trim", WHITE, skip="kbt")
            h._sashes((c0, z0 + 0.55, c1, z1), "fix", (1, 4), WHITE)
            h.slab((c0, z0, c1, z0 + 0.55), 0.03, [(c0 + 0.05, z0 + 0.08, c1 - 0.05, z0 + 0.47)], "trim", WHITE, 0.01)
            h.holes.append((p0, z0, p1, z1))
        m.box((whole[0], -0.055, floor - 0.01), (whole[2], 0.09, floor + 0.012), "trim", hue("#c4bfb2", "trim"), skip="kb")
        for x in (5.12, 7.68):
            lantern(h, x, floor + 1.65, much=0.6, tint=hue("#a8772c", "metal"), snow=False)
        number(h, "1540", 7.52, floor + 2.02, 0.085)
        h.bell(7.45, floor + 1.2)
        h.strings = 180
    for x0, y0, yaw, w in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        tops = None if yaw == 180 else r.gable(D, turn=yaw < 0)
        with h.wall((x0, y0, 0), yaw, w, -0.3, top, blue, patches=[(0, -0.3, w, 0.42, *OLD)], tops=tops, corners=WHITE, corner_from=0.42):
            if yaw == 180:
                for x in (1.5, 4.4, 8.6, 11.5):
                    h.window(x, 4.22, 0.86, 1.4, grid=(3, 2), behind="tied", much=0.08 if x < 5 else 0, cloth=lace)
                bare(2.0, floor + 1.05, 1.1, 1.0, grid=(3, 1))
                back = (5.0 - 0.455, floor, 5.0 + 0.455, floor + 2.05)  # ajar: one goes out to the garden
                h.way(back)
                ring(m, back, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
                m.box((back[0], -0.05, floor - 0.02), (back[2], 0.09, floor + 0.012), "trim", hue("#c4bfb2", "trim"), skip="kb")
                bare(10.8, floor + 0.62, 1.9, 1.5, DH2, (3, 2))
                porthole(h, 7.4, floor + 1.64, 0.19)
                vents(h, 8.7)
            else:
                h.window(5.8 if yaw > 0 else 2.4, 4.22, 0.86, 1.4, grid=(3, 2), shutters=navy, behind="tied", much=0.06, candles=1, cloth=lace)
                attic(h, r, w / 2, 0.5, 0.7)
    # One-car garage, set back.
    with h.wall((R, 1.4, 0), 0, 3.5, -0.3, g.front, blue, corners=WHITE, ends="r"):
        h.garage(8.8 - R, 2.5, 2.13, cols=4, paint=coat("#dcdad0"))
        lantern(h, 0.5, 1.75, much=0, tint=BLACK, tall=0.3)
    with h.wall((10.1, 1.4, 0), 90, 6.1, -0.3, 3, blue, tops=g.gable(6.1, 1.4), corners=WHITE):
        h.window(3.0, 1.1, 0.8, 1.0, grid=(2, 2), behind="dark", much=0)
        attic(h, g, 3.05, 0.45, 0.5)
    with h.wall((10.1, 7.5, 0), 180, 3.5, -0.3, g.front, blue, corners=WHITE, ends="l"):
        meter(h, 2.6)
    h.strings = 183
    with h.at((0, D, 0), 180):  # the kitchen's step: trodden today
        steps = stoop(h, -2.2, -1.0, 0, 1.0, floor, 4, mat="concrete", snow=0.03, solid=False)
        rail(h, [(-1.06, -0.03, floor), (-1.06, steps[0][0] + 0.04, floor), (-1.06, steps[-1][0] + 0.06, steps[-1][1])], snow=0.06)
    # The porch: boards on brick, square posts, a white rail with minis looped along it.
    noses = stoop(h, -4.0, 4.0, 0, 1.75, floor, 4, 0.27, steps=(-1.05, 1.05), mat="brick_old", top="planks", top_tint=(0.75, 0.76, 0.78, 0), snow=0.035, solid=False)  # one walks up it
    mat(h, 0, -0.4, floor + 0.03, tint=hue("#4a4438", "wool"))
    for x in (-3.9, -1.2, 1.2, 3.9):
        post(h, x, -1.66, floor, 3.2, 0.17, round_=True)
    with h.wall((-1.35, -2.02, 0), 0, 2.7, 3.38, 4, blue, tops=peak(n, 2.7)):
        pass
    for s in (-1, 1):
        rail(h, [(s * 3.82, -1.66, floor), (s * 1.3, -1.66, floor)], kind="wood", posts=False, snow=0.055)
        rail(h, [(s * 3.9, -0.02, floor), (s * 3.9, -1.58, floor)], kind="wood", posts=False, snow=0.055)
        rail(h, [(s * 1.12, noses[0][0] + 0.02, floor), (s * 1.12, noses[-1][0] + 0.08, noses[-1][1])], kind="wood", snow=0.045)
        x0, x1 = sorted((s * 3.8, s * 1.32))
        loops = 3
        path = []
        for k in range(loops * 8 + 1):
            t = k / (loops * 8)
            path.append((x0 + (x1 - x0) * t, -1.735, floor + 0.86 - 0.2 * abs(math.sin(t * loops * math.pi))))
        garland(h, path, 0.034, tag=f"rail{s}")
        string(h, [(x, y - 0.045, z) for x, y, z in path], "mini", 0.075, ("white",), neat=0.6, wrong=0, dead=0.02, way=(0, -0.8, -0.3), tag=f"rail{s}", tail=0, slump=0, per=50, wound=True)
        feed(h, [(s * 3.8, -1.78, floor + 0.86), (s * 3.86, -1.765, floor + 0.78), (s * 3.86, -1.765, floor + 0.075), (s * 3.83, -1.5, floor + 0.05), (s * 3.79, -0.2, floor + 0.05), (s * 3.74, -0.05, floor + 0.09), (s * 3.74, -0.008, floor + 0.2), (s * 3.74, -0.008, floor + 0.62), (s * 3.6, -0.008, floor + 0.64), *down(h, s * 3.6, 0, floor + 0.38)], r=0.0026)
    for k, (x, w, t) in enumerate(((-5.55, 1.4, 1.0), (-7.3, 1.25, 1.35), (5.5, 1.35, 0.95), (7.0, 0.8, 0.7))):
        bush(h, x, -0.62 if abs(x) < 7 else 0.4, w, w * 0.8, t, 2.3, seed=30 + k)
    bush(h, -2.6, -2.12, 1.5, 0.7, 0.62, 3.2, seed=41)
    bush(h, 2.6, -2.12, 1.5, 0.7, 0.62, 3.2, seed=42)
    chimney(h, L + 0.2, L + 0.95, 3.5, 4.5, 7.2, 9.3, "brick_old", smoke=True)
    pipe(h, r, 2.4, 5.7)
    downspout(h, L + 0.08, -0.38, 5.98, 0.0)
    downspout(h, R - 0.08, -0.38, 5.98, 0.0)
    for x in (L + 0.08, R - 0.08):
        drain(h, r, x)
    drain(h, g, 10.0)
    if h.fine:
        a.solid_box(R, 1.4, 10.1, 7.5)
        a.floor([(-4.0, -1.75), (4.0, -1.75), (4.0, 0), (-4.0, 0)], floor + 0.03, "snow")
        a.floor([(1.0, D), (2.2, D), (2.2, D + 1.0), (1.0, D + 1.0)], floor + 0.02, "snow")
        for k in range(1, 4):
            z, y = floor * (4 - k) / 4, 1.75 + 0.27 * k
            a.floor([(-1.05, -y), (1.05, -y), (1.05, 0.27 - y), (-1.05, 0.27 - y)], z + 0.03, "snow")
            y = D + 1.0 + 0.28 * k
            a.floor([(1.0, y - 0.28), (2.2, y - 0.28), (2.2, y), (1.0, y)], z + 0.02, "snow")
    # The wreath hangs on the front door, which stands open into the hall (tools/candles/cawalls.py, `leaf`).
    with h.at((0.433, 0.158, 0), 62), h.at((0.434, 0.0185, 0), 180):
        n, h.strings = h.strings, 179
        wreath(h, 0, floor + 1.52, -0.004, 0.24, bow="#e8e2d2", lights={"n": 22, "colors": ("white",)})
        h.strings = n


SNOWFLAKE = [(0.0, 0.0), (0.028, 0.03), (0.02, 0.055), (0.05, 0.075), (0.02, 0.085), (0.026, 0.115), (0.0, 0.135)]


def flake(h: House, x: float, z: float, size: float, turn: float, y: float = 0.082) -> None:
    """Folded paper, snipped with round-ended scissors, taped to the inside of the glass."""
    if not h.fine:
        return
    for k in range(6):
        q = turn + k * math.pi / 3
        c, s = math.cos(q), math.sin(q)
        arm = SNOWFLAKE + [(-u, v) for u, v in SNOWFLAKE[-2:0:-1]]
        pts = [(x + size * (u * c - v * s) * 7, y + k * 0.0008, z + size * (u * s + v * c) * 7) for u, v in arm]
        h.m.add([*pts], [range(len(pts))], "curtain", hue("#f4f2ec", "curtain"))


def kids(h: House) -> None:
    """Three children and one box of lights each. They were allowed as high as they could reach."""
    _m, a = h.m, h.a
    L, S, R, D, floor = -9.4, -3.35, 9.4, 7.9, 0.4
    almond, green = ("siding_wide", hue("#dccf9f", "siding_wide")), coat("#2c4433")
    r = roof(h, S - 0.05, R + 0.3, -0.5, D + 0.5, 3.12, 0.34, walls=(S, R, 0, D), slides=[(6.7, 1.2, 0.5)])
    g = gable_front(h, L - 0.45, S + 0.45, -0.75, D + 0.3, 5.05, 0.36, (L, S, -0.35, D), rakes=(True, True))
    top = r.front
    band = 2.42
    # The tall end: garage below, two bedrooms above.
    with h.wall((L, -0.35, 0), 0, S - L, -0.3, 6, almond, patches=[(0, -0.3, S - L, band, *OLD)], tops=peak(g, S - L), corners=WHITE, corner_from=band):
        h.garage(-6.4 - L, 4.88, 2.13, cols=8, paint=coat("#e2dac0"))
        h.ledge(0, S - L, band, "brick_old")
        lantern(h, 5.72, 1.72, much=0.45, tint=BLACK, tall=0.3)
        for k, x in enumerate((1.6, 4.45)):
            q = h.window(x, 3.42, 1.3, 1.12, SLIDE, shutters=green, behind="curtain", much=(0.12, 0.07)[k], cloth=hue(("#9db4d6", "#eec3b4")[k], "curtain"), look=("parted", "aside")[k], thing=("bear", "bowl")[k], part=("poster", "gallery")[k], paper=("blue", "cream")[k], gap=(0.3, 0.0)[k])
            for i in range(4):
                flake(h, q[0] + (q[2] - q[0]) * (0.16 + 0.23 * i), q[1] + 0.3 + 0.5 * ((i * 0.618 + 0.3 * k) % 1), 0.1 + 0.05 * (i % 2), i * 0.7)
        attic(h, g, (S - L) / 2, 0.55, 0.42)
    with h.wall((S, D, 0), 180, S - L, -0.3, 6, almond, patches=[(0, -0.3, S - L, band, *OLD)], tops=peak(g, S - L), corners=WHITE, corner_from=band):
        h.window(1.6, 3.42, 1.3, 1.12, SLIDE, behind="curtain", much=0.1)
        h.window(4.5, 1.1, 1.0, 0.7, SLIDE, behind="dark", much=0)
        attic(h, g, (S - L) / 2, 0.55, 0.42)
    side = g.z - g.fascia + 0.03
    with h.wall((L, D, 0), -90, D + 0.35, -0.3, side, almond, patches=[(0, -0.3, D + 0.35, band, *OLD)], corners=WHITE, corner_from=band):
        h.window(3.0, 3.42, 1.0, 1.1, SLIDE, behind="curtain", much=0.1, cloth=hue("#9db4d6", "curtain"))
        meter(h, 5.2)
    with h.wall((S, -0.35, 0), 90, D + 0.35, -0.3, side, almond, corners=WHITE, corner_from=2.9, ends="l"):
        pass
    # The low end: door, picture window, a small bedroom.
    with h.wall((S, 0, 0), 0, R - S, -0.3, top, almond, patches=[(0, -0.3, R - S, 0.86, *OLD)], corners=WHITE, corner_from=0.86, ends="r"):
        h.ledge(0, 2.7, 0.86, "brick_old")
        h.ledge(3.95, R - S, 0.86, "brick_old")
        b = h.window(1.5, floor + 0.95, 0.8, 1.1, (("case", 1),), behind="room")
        h.room("bakery", 0.2, 2.8, 3.1, floor, floor + 2.44, [b], seed=96, name="bakery", far=2200)
        h.handprint(b[0] + 0.2, b[1] + 0.3)
        h.door(3.35, floor + 0.02, coat("#8e2a1c"), style="lights", storm=coat("#d8d5ca"), hall=0.2)
        wreath(h, 3.35, floor + 1.34, -0.02, 0.2, lights={"n": 10, "colors": FACTORY})  # hung at the height of the one who hung it
        lantern(h, 4.18, floor + 1.62, much=0.7, tint=BLACK)
        h.bell(3.96, floor + 1.15)
        w = h.window(7.0, floor + 0.55, 2.5, 1.45, PICTURE, shutters=green, behind="room")
        h.room("living", 4.35, 9.35, 4.3, floor, floor + 2.44, [w], seed=17, name="living", sofa="plaid_blue", sofa_style="square", tv="snowman", wall="cream", carpet="rust", curtains="drapes", drape="#8a6a3a", stockings=5, tale="handmade", without=("cards", "photos"))
        for i, (x, z, q) in enumerate(((0.12, 0.9, 0.12), (0.36, 1.18, 0.1), (0.84, 1.12, 0.14), (0.9, 0.3, 0.1), (0.1, 0.35, 0.1))):
            flake(h, w[0] + (w[2] - w[0]) * x, w[1] + z, q, i * 1.1)
        k = h.window(11.2, floor + 0.95, 1.3, 1.1, SLIDE, shutters=green, behind="room")
        h.room("kidsroom", 9.6, 12.6, 3.2, floor, floor + 2.44, [k], preset="bunk", name="kids", detail=7000, far=1800)
        flake(h, k[0] + 0.25, k[1] + 0.8, 0.12, 0.3)
        flake(h, k[2] - 0.2, k[1] + 0.35, 0.09, 1.3)
    with h.wall((R, 0, 0), 90, D, -0.3, top, almond, tops=r.gable(D), corners=WHITE):
        h.window(5.6, floor + 0.95, 1.0, 1.0, SLIDE, behind="curtain", much=0.09)
        vents(h, 2.0)
        attic(h, r, D / 2, 0.55, 0.42)
        h.quoin("l", 0.86, OLD, D)
    with h.wall((R, D, 0), 180, R - S, -0.3, top, almond, corners=WHITE, ends="l"):
        h.window(2.0, floor + 0.95, 1.2, 1.0, SLIDE, behind="curtain", much=0.02)
        h.window(5.4, floor + 1.1, 1.1, 0.95, behind="curtain", much=0.13, cloth=hue("#f0dca0", "curtain"))
        h.door(8.2, floor + 0.02, coat("#aba693"), style="fan", hall=0.1)
        h.window(10.6, floor + 0.55, 1.6, 1.4, DH2, behind="curtain", much=0.1)
        outlet(h, 9.3, 0.6)
    back_stoop(h, R - 8.9, R - 7.5, D, floor, 2)
    stoop(h, -0.85, 0.95, 0, 1.25, floor, 2, 0.32, mat="brick_old")
    rail(h, [(0.88, -0.05, floor), (0.88, -1.2, floor)])
    # One string on the gutter (father, October ladder, bad temper), the rest at child height.
    string(h, eave(r, 2.0, R + 0.25), "c9", EAVE, neat=0.1, count=14, tag="eave", tail=0.9, slump=0.19)
    low = [(4.45 + S, -0.08, 1.35), (5.2 + S, -0.08, 0.98), (6.6 + S, -0.1, 0.86), (8.3 + S, -0.1, 0.9), (8.95 + S, -0.08, 1.45), (9.5 + S, -0.08, 1.15), (10.3 + S, -0.08, 1.3), (12.4 + S, -0.08, 1.02)]
    string(h, low, "c7", 0.3, neat=0.0, tag="low", way=(0, -0.7, -0.6), tail=0.4, slump=0.3, dead=0.06, wrong=0.3)
    mains(h, (2.0, r.y0 - 0.18, r.z - 0.115), 1.5, r.z - 0.145, 0, 0.55, ledge=0.86)
    feed(h, [(*low[0][:2], low[0][2]), (1.1, -0.01, 1.28), (1.1, -0.01, 0.92), (1.1, -0.06, 0.88), (1.1, -0.06, 0.77), (1.1, -0.008, 0.73), (1.5, -0.008, 0.71)])
    feed(h, [(0.5, -0.045, 0.55), (0.57, -0.04, 0.49), (0.72, -0.01, 0.47), (1.2, -0.01, 0.5), (1.49, -0.012, 0.69)])
    feed(h, [(-0.5, -0.045, 0.55), (-0.49, -0.062, 0.46), (-0.46, -0.064, 0.425), (0.46, -0.064, 0.425), (0.5, -0.05, 0.47), (0.57, -0.04, 0.49)])  # taped along the sill, where everybody steps over it
    # Two short ones up the door's frame, taped to it, each as far as its owner could reach.
    for x, top, tag in ((-0.5, 1.98, "doorleft"), (0.5, 1.66, "doorright")):
        string(h, [(x, -0.045, 0.55), (x * 1.02, -0.045, 1.1), (x * 0.98, -0.045, top)], "c7", 0.27, neat=0.45, tag=tag, way=(0, -0.9, -0.3), tail=0, slump=0.05, wrong=0.3)
    string(h, [(L + 0.3, -0.42, 1.5), (L + 0.33, -0.44, 0.6), (L + 0.28, -0.42, 0.1)], "c7", 0.3, neat=0.0, tag="post", way=(0, -0.8, -0.4), tail=0, whole=True)
    feed(h, [(L + 0.28, -0.42, 0.1), (L + 0.27, -0.43, 0.03), (L + 0.2, -0.5, -0.12)])
    # Every bulb that was left went on one bush.
    bush(h, -2.3, -0.62, 1.35, 1.1, 1.0, 2.3, lights={"n": 48, "space": 0.17, "low": -12, "high": 80, "wrong": 0.3}, seed=50)
    bush(h, 2.05, -0.55, 1.0, 0.9, 0.62, 2.5, lights={"n": 7, "space": 0.2, "low": -5, "high": 40, "kind": "c7"}, seed=51)
    bush(h, 6.35, -0.55, 1.1, 0.9, 0.7, 2.5, seed=52)
    bush(h, 8.9, -0.6, 1.1, 1.0, 0.95, 2.2, lights={"n": 16, "spread": 95, "high": 50}, seed=53)
    pipe(h, r, 3.2, 5.6)
    pipe(h, r, 6.0, 5.2, 0.45, 0.06, cap=True)
    chimney(h, S + 0.05, S + 0.8, 4.6, 5.5, 4.0, 6.6, "brick_old", smoke=True)
    downspout(h, R - 0.1, -0.56, 3.02, 0.0)
    drain(h, r, R - 0.1)
    drain(h, g, D - 0.12)
    icicles(h, [(5.9, 7.5)], -0.615, 3.03, "k", 0.3)
    if h.fine:
        a.solid_box(L, -0.35, S, D)
        a.solid_box(S, 0, R, D)
        a.sound("tv", (3.6, 0.6, 1.2))


def blue(h: House) -> None:
    """One colour, bought for one house: deep blue, nothing else, and behind the curtains a few lamps low.
    Below the roof only the outside: what stands behind the ground floor's windows and the open door is `blue_in`, built by tools/blue/, whose bplan.py holds the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -4.9, 4.8, 7.3, 0.45
    grey = ("siding_wide", hue("#b9bcb8", "siding_wide"))
    dim = coat("#4a5a6c")
    r = roof(h, L - 0.12, R + 0.12, -0.28, D + 0.28, 3.06, 0.95, walls=(L, R, 0, D))
    g = gable_front(h, 5.65, 9.15, 1.7, 7.6, 2.62, 0.6, (5.85, 8.95, 2.0, 7.4), rakes=(True, True))
    top = r.front

    def bare(*where: float, **more: object) -> Rect:
        """A window of the ground floor. It counts as those with a box behind them do, or the windows upstairs would all be furnished anew."""
        h.windows += 1
        return h.window(*where, behind="room", **more)  # type: ignore[arg-type]

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, grey, patches=[(0, -0.3, R - L, 0.3, "concrete", PLAIN)], corners=WHITE, corner_from=0.3):
        bare(1.35, floor + 0.7, 0.92, 1.4, grid=(3, 2), trim=0.085, shutters=dim)
        bare(3.25, floor + 0.7, 0.92, 1.4, grid=(3, 2), trim=0.085, shutters=dim)
        # The front door stands open: a frame, a sill, and the hole.
        way = (4.9 - 0.455, floor, 4.9 + 0.455, floor + 2.05)
        h.way(way)
        ring(m, way, 0.12, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((way[0], -0.04, floor - 0.03), (way[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        lantern(h, 5.72, floor + 1.6, much=0, tint=BLACK)
        # The one he sits in.
        h.window(7.55, floor + 0.7, 1.7, 1.4, DH2, (3, 2), trim=0.085, shutters=dim, behind="room")
        h.strings = 137  # what hung in his room went in with it; the strings outside keep their numbers
        number(h, "1528", 5.56, floor + 1.95, 0.085, tint=BLACK)
        h.bell(5.6, floor + 1.15)
    for x0, y0, yaw, w in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, top, grey, tops=None if yaw == 180 else r.gable(D, turn=yaw < 0), corners=WHITE):
            if yaw == 180:
                bare(2.8, floor + 1.05, 0.9, 1.0, grid=(3, 1))  # over the sink, over the tub, the bedroom's
                h.window(5.98, floor + 1.3, 0.6, 0.7, behind="room")
                bare(7.6, floor + 0.8, 0.9, 1.25, grid=(3, 2))
                way_out(h, 4.6, floor)
                behind.trellis(h, 1.2, 0.12)
                behind.pots(h, 5.85, 0.07)
                lantern(h, 5.4, floor + 1.62, much=0.16, tint=behind.ZINC)
            else:
                attic(h, r, w / 2, 0.45, 0.6)
                h.window(w / 2, 3.75, 0.8, 1.15, grid=(3, 2), shutters=dim, behind="curtain", much=0.08 if yaw > 0 else 0)
                bare(w / 2 + 1.4, floor + 0.8, 0.8, 1.2, grid=(3, 2))
                if yaw < 0:
                    meter(h, 1.6)
                    vents(h, 5.6)
                    tap(h, 6.6)
    with h.wall((5.85, 2.0, 0), 0, 3.1, -0.3, 4, grey, tops=peak(g, 3.1), corners=WHITE):
        h.garage(1.55, 2.5, 2.05, cols=4, paint=coat("#c9ccc8"), windows=True)
        attic(h, g, 1.55, 0.36, 0.36)
    for x0, y0, yaw, w in ((8.95, 2.0, 90, 5.4), (5.85, 7.4, -90, 5.4)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, g.z - g.fascia + 0.03, grey, corners=WHITE):
            pass
    with h.wall((8.95, 7.4, 0), 180, 3.1, -0.3, 4, grey, tops=peak(g, 3.1), corners=WHITE):
        attic(h, g, 1.55, 0.36, 0.36)
    back_stoop(h, R - 5.2, R - 4.0, D, floor, 2, used=True)
    stoop(h, -0.9, 0.9, 0, 1.1, floor, 3, 0.29, solid=False)  # one walks up it
    mat(h, 0, -0.35, floor + 0.03, tint=hue("#30343a", "wool"), under=True)
    for x in (-0.84, 0.84):
        rail(h, [(x, -0.08, floor), (x, -1.06, floor), (x, -1.6, 0.15)])
    only = {"colors": ("blue",), "wrong": 0}
    string(h, eave(r, L - 0.05, R + 0.05), "c9", EAVE, neat=0.6, tag="eave", dead=0.05, tail=0.3, **only)
    string(h, [(-0.62, -0.09, floor + 0.1), (-0.62, -0.09, floor + 2.2), (0.62, -0.09, floor + 2.2), (0.62, -0.09, floor + 0.1)], "c9", 0.3, neat=0.6, tag="door", way=(0, -0.8, -0.5), tail=0, slump=0.03, whole=True, **only)
    string(h, rake_line(g, 5.65, 9.15, 1.64), "c9", EAVE, neat=0.55, tag="garage", tail=0.4, slump=0.08, **only)
    for x in (-0.84, 0.84):
        spiral(h, (x, -0.04, floor + 0.86), (x, -1.06, floor + 0.86), 0.045, 0.16, "c7", 0.2, ("blue",), tag=f"{x}")
    mains(h, (L - 0.05, r.y0 - 0.18, r.z - 0.115), L + 0.2, r.z - 0.145, 0, 0.55)
    feed(h, [(-0.62, -0.09, floor + 0.1), (-0.7, -0.03, floor + 0.12), (-0.885, -0.012, floor + 0.16), (-1.15, -0.012, floor + 0.2), *down(h, -1.15, 0, floor + 0.02)])
    feed(h, [(-0.885, -0.04, floor + 0.86), (-0.885, -0.01, floor + 0.8), (-0.885, -0.012, floor + 0.15)])
    feed(h, [(0.795, -0.04, floor + 0.86), (0.795, -0.01, floor + 0.8), (0.795, -0.01, floor + 0.16), (0.62, -0.09, floor + 0.1)])
    feed(h, [(5.65, 1.595, 2.53), (5.76, 1.8, 2.47), (5.99, 1.97, 2.42), (5.99, 1.994, 2.3), *down(h, 5.99, 2.0, 0.7)])
    # The storm door, held back on its chain; the wreath hangs on the blue door behind it, which stands open into the hall (tools/blue/bwalls.py, `leaf`).
    storm = coat("#c9ccc8")
    with h.at((0.44, -0.03, 0), -79):
        z0, z1, mid, wide = floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.3)):
            m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
        if h.fine:
            for u, v in ((z0 + 0.3, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
            catch(h, wide - 0.033, -0.012, floor + 1.0)
            with h.at((wide - 0.033, 0.012, 0), 180):
                catch(h, 0, 0, floor + 1.0)
            a.solid_box(0, -0.03, wide, 0.03)
    with h.at((0.433, 0.158, 0), 83), h.at((0.44, 0.004, 0), 180):
        n, h.strings = h.strings, 0
        wreath(h, 0, floor + 1.42, -0.014, 0.2, bow=None, lights={"n": 18, "colors": ("blue",)}, lead=(0.44, -0.0135, 0.61))
        h.strings = n
    for k, (x, w, t) in enumerate(((-4.2, 1.15, 0.95), (-2.6, 1.1, 0.8), (1.75, 1.0, 0.85), (3.6, 1.2, 0.7))):
        bush(h, x, -0.62, w, w * 0.85, t, 2.4, lights={"n": (20, 16, 17, 14)[k], "colors": ("blue",), "wrong": 0, "low": -8}, seed=60 + k)
    chimney(h, 0.15, 0.95, 3.35, 3.95, 5.8, 7.5, "brick_old", smoke=True)  # it comes down between the passage and the living room
    pipe(h, r, 2.4, 5.4)
    downspout(h, L + 0.08, -0.34, 2.96, 0.0)
    for x in (L + 0.08, R - 0.08):
        drain(h, r, x)
    drain(h, g, 7.28)
    drain(h, g, 7.28, front=True)
    icicles(h, [(1.6, 3.4)], -0.395, 2.97, "b", 0.22)
    if h.fine:
        for z, y0, y1 in ((floor, -1.1, 0.0), (floor * 2 / 3, -1.39, -1.1), (floor / 3, -1.68, -1.39)):
            a.floor([(-0.9, y0), (0.9, y0), (0.9, y1), (-0.9, y1)], z + 0.02, "snow")
        a.solid_box(5.85, 2.0, 8.95, 7.4)
        a.sound("hum", (0.7, -0.2, 0.6))


def engineer(h: House) -> None:
    """He drew it first. Every edge the house has, a bulb every fifteen inches, sockets all the same way; the string on the garage goes by a flasher of his own.
    Of the ground floor only the outside: what stands behind its windows and the open door is `engineer_in`, built by tools/engineer/, whose enplan.py holds the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -3.9, 8.6, 8.2, 0.45
    tan = ("siding", hue("#c6bfae", "siding"))
    slate = coat("#66757f")
    r = roof(h, L - 0.3, R + 0.3, -0.35, D + 0.35, 5.95, 0.5, walls=(L, R, 0, D))
    g = gable_front(h, -9.75, -3.55, -1.6, 6.2, 3.0, 0.55, (-9.45, -3.85, -1.2, 6.0), rakes=(True, True))
    top = r.front
    band = 3.05

    def bare(*where: float | tuple, **more: object) -> None:
        """A window of the ground floor. It counts as those with a box behind them do, or the windows upstairs would all be furnished anew."""
        h.windows += 1
        h.window(*where, behind="room", **more)  # type: ignore[arg-type]

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, tan, patches=[(0, -0.3, R - L, band, *OLD)], corners=WHITE, corner_from=band):
        h.ledge(0, 3.2, band, "brick_old")
        h.ledge(4.7, R - L, band, "brick_old")
        h.window(1.45, floor + 0.62, 1.1, 1.5, grid=(3, 2), behind="room")
        # The front door stands open: a frame with its side light, a sill, and the hole.
        way, light = (3.9 - 0.455, floor, 3.9 + 0.455, floor + 2.05), (3.9 + 0.505, floor + 0.57, 3.9 + 0.825, floor + 2.05)
        h.way(way)
        ring(m, (way[0], floor, light[2], way[3]), 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((way[2], 0.0, floor), (light[0], 0.09, way[3]), "trim", WHITE, skip="kbt")
        h.holes.append((way[2], floor, light[2], way[3]))
        h._sashes(light, "fix", (1, 4), WHITE)
        h.slab((light[0], floor, light[2], light[1]), 0.03, [(light[0] + 0.05, floor + 0.08, light[2] - 0.05, floor + 0.49)], "trim", WHITE, 0.01)
        m.box((way[0], -0.04, floor - 0.03), (light[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        lantern(h, 3.1, floor + 1.7, much=0.7, tint=BLACK)
        number(h, "1516", 2.94, floor + 2.12, 0.1, tint=BLACK)
        h.bell(4.92, floor + 1.15)
        h.window(8.6, floor + 0.55, 2.7, 1.55, PICTURE, (2, 2), shutters=slate, louvre=False, behind="room")
        if h.fine:  # the signal's pair comes up out of the snow in a pipe, and goes in under the eave of the window at two porcelain tubes
            x = 10.52
            m.tube([(x, -0.035, -0.2), (x, -0.035, 2.24)], 0.0135, "metal", 10, hue("#6e7476", "metal"), caps=False)
            m.lathe([(0.0135, 2.235), (0.022, 2.24), (0.024, 2.262), (0.016, 2.28), (0.0004, 2.284)], "metal", 14, (x, -0.035, 0), hue("#6e7476", "metal"))
            for z in (0.35, 1.3, 2.1):
                m.box((x - 0.022, -0.05, z), (x + 0.022, 0, z + 0.018), "metal", hue("#5a6062", "metal"), skip="k")
            for s in (-1, 1):
                m.tube([(x + s * 0.008, -0.035, 2.245), (x + s * 0.03, -0.055, 2.225), (x + s * 0.07, -0.05, 2.30), (x + s * 0.087, -0.02, 2.355), (x + s * 0.087, 0.002, 2.355)], 0.0035, "metal", 7, hue("#5f8f7c", "metal"), caps=False)
        for x, w_ in ((1.6, 1.0), (4.3, 1.0), (7.4, 1.0), (10.4, 1.0)):
            h.window(x, 4.15, w_, 1.35, grid=(3, 2), shutters=slate, louvre=False, behind="blind" if x == 7.4 else "curtain", much={1.6: 0.09, 4.3: 0.08, 7.4: 0.12, 10.4: 0.0}[x], down=1.0, thing={1.6: "ship", 4.3: "clock"}.get(x))
    for x0, y0, yaw, w in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, top, tan, tops=None if yaw == 180 else r.gable(D, turn=yaw < 0), corners=WHITE):
            if yaw < 0:
                attic(h, r, w / 2, 0.5, 0.7)
            if yaw == 180:
                for x in (2.0, 6.2, 10.4):
                    h.window(x, 4.15, 1.0, 1.35, grid=(3, 2), behind="curtain", much={2.0: 0.09, 6.2: 0.0, 10.4: 0.1}[x])
                bare(2.4, floor + 1.0, 1.4, 1.05, DH2)
                # Her door, open tonight: he has been out at the garden's line
                back = (R - 2.655, floor, R - 1.745, floor + 2.05)
                h.way(back)
                ring(m, back, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
                m.box((back[0], -0.04, floor - 0.03), (back[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
            elif yaw == 90:
                h.window(5.8, 4.15, 0.9, 1.3, behind="curtain", much=0.08)
                h.quoin("l", band, OLD, D)
                meter(h, 5.75)
                vents(h, 6.7)
    with h.wall((-9.45, -1.2, 0), 0, 5.6, -0.3, 5, tan, patches=[(0, -0.3, 5.6, 1.0, *OLD)], tops=peak(g, 5.6), corners=WHITE, corner_from=1.0):
        h.garage(-6.6 + 9.45, 4.88, 2.13, cols=8, paint=coat("#d6d2c6"))
        attic(h, g, 2.8, 0.55, 0.55)
    for x0, y0, yaw, w in ((-3.85, -1.2, 90, 7.2), (-9.45, 6.0, -90, 7.2)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, g.z - g.fascia + 0.03, tan, patches=[(0, -0.3, w, 1.0, *OLD)], corners=WHITE, corner_from=1.0):
            pass
    with h.wall((-3.85, 6.0, 0), 180, 5.6, -0.3, 5, tan, tops=peak(g, 5.6), corners=WHITE):
        h.door(1.4, 0.05, coat("#d8d4c8"), hall=0)
        attic(h, g, 2.8, 0.55, 0.55)
    p = shed_porch(h, -1.7, 2.1, -1.75, 0, 3.12, 0.3, thick=0.14)
    stoop(h, -1.55, 1.95, 0, 1.5, floor, 3, 0.3, steps=(-0.75, 0.85), mat="brick_old", snow=0.03, solid=False)  # one walks up it
    mat(h, 0, -0.35, floor + 0.03, tint=hue("#2a2c30", "wool"))
    for x in (-1.4, 1.8):
        post(h, x, -1.42, floor, 2.78, 0.13)
    with h.at((0, D, 0), 180):
        stoop(h, -(R - 5.8), -(R - 7.0), 0, 1.0, floor, 3, mat="concrete", snow=0.03, solid=False)
    exact = {"neat": 1.0, "wrong": 0.0, "dead": 0.0, "tail": 0.0}
    face = {"way": (0, -1, 0), **exact}
    string(h, eave(r, L - 0.2, R + 0.2), "c9", 0.38, tag="eave", **exact)
    ridge = r.ridge + 0.21
    string(h, [(L - 0.2, D / 2 - 0.12, ridge), (R + 0.2, D / 2 - 0.12, ridge)], "c9", 0.38, tag="ridge", way=(0, 0, 1), **exact)
    for x in (L + 0.03, R - 0.03):
        string(h, [(x, -0.085, 3.2 if x < 0 else 0.35), (x, -0.085, 5.6)], "c9", 0.38, tag=f"corner{x}", **face)
    string(h, [(-9.7, -1.72, 2.92), (-6.65, -1.72, 2.92 + 0.55 * 3.05), (-3.6, -1.72, 2.92)], "c9", 0.38, tag="gable", blink=2, **face)
    for x in (-9.42, -3.88):
        string(h, [(x, -1.285, 0.3), (x, -1.285, 2.7)], "c9", 0.38, tag=f"post{x}", **face)
    porch = eave(p, -1.65, 2.05)
    string(h, porch, "c9", 0.38, tag="porch", **exact)
    # Everything he hung comes to one board by the garage, down the wall side by side, a finger apart: a grey box with a hasp, a row of sockets under it, over each a plate with its number. Eave, ridge, corner, porch, and one that is spare.
    if h.fine:
        bx, bz = -3.40, 1.42
        m.bevel_box((bx - 0.16, -0.10, bz), (bx + 0.16, 0.002, bz + 0.40), 0.007, "metal", hue("#7d8584", "metal"))
        m.bevel_box((bx - 0.148, -0.108, bz + 0.055), (bx + 0.148, -0.098, bz + 0.388), 0.004, "metal", hue("#8b9392", "metal"))
        m.box((bx + 0.105, -0.122, bz + 0.20), (bx + 0.128, -0.106, bz + 0.26), "metal", BLACK, skip="k")
        m.box((bx - 0.172, -0.115, bz + 0.40), (bx + 0.172, 0, bz + 0.408), "metal", hue("#6d7574", "metal"), skip="k")
        h.snow_bar([(bx - 0.15, -0.055, bz + 0.408), (bx + 0.15, -0.055, bz + 0.408)], 0.1, 0.035, seg=0.1, tag="board")
        slots = [bx - 0.12 + 0.06 * k for k in range(5)]
        for k, x in enumerate(slots):
            m.box((x - 0.020, -0.1095, bz + 0.016), (x + 0.020, -0.1075, bz + 0.042), "enamel", hue("#d8d2bc", "enamel"), skip="k")
            m.box((x - 0.012, -0.1102, bz + 0.025), (x - 0.002 + 0.004 * (k % 3), -0.1094, bz + 0.032), "metal", BLACK, skip="k")
        m.tube([(bx + 0.13, -0.03, -0.2), (bx + 0.13, -0.03, bz + 0.004)], 0.0125, "metal", 10, hue("#6e7476", "metal"), caps=False)
        up, low = r.z - 0.145, 3.05
        side = lambda k: (bx - 0.19 - 0.018 * k) if k < 2 else (bx + 0.19 + 0.018 * (k - 2))  # the leads pass the box to its left and right, loop below it, and go in from underneath
        wall = lambda k: [(side(k), -0.008, low + 0.09), (side(k), -0.062, low + 0.03), (side(k), -0.062, low - 0.09), (side(k), -0.034, low - 0.13), (side(k), -0.034, bz - 0.02), (side(k) + (slots[k] - side(k)) * 0.5, -0.055, bz - 0.12 - 0.012 * k), (slots[k], -0.055, bz - 0.055), (slots[k], -0.055, bz + 0.004)]
        x, y, z = L - 0.2, r.y0 - 0.18, r.z - 0.115
        feed(h, [(x, y, z), (side(0), y, z - 0.004), (side(0), y + 0.05, z - 0.012), (side(0), y + 0.2, up - 0.006), (side(0), -0.03, up - 0.008), (side(0), -0.008, up - 0.2), *wall(0)], plug=True)
        top = r.ridge + 0.17  # the ridge's own comes down along the edge of the roof
        feed(h, [(x, D / 2 - 0.12, ridge), (x - 0.115, D / 2 - 0.3, top - 0.09), (x - 0.115, r.y0 + 0.05, r.z + 0.05), (x - 0.06, y + 0.02, z - 0.03), (side(1), y + 0.02, z - 0.03), (side(1), y + 0.2, up - 0.010), (side(1), -0.03, up - 0.012), (side(1), -0.008, up - 0.2), *wall(1)], plug=True)
        feed(h, [(L + 0.03, -0.085, 3.2), (L + 0.10, -0.03, 3.24), (side(2), -0.008, 3.26), *wall(2)], plug=True)
        x, y, z = porch[0]
        feed(h, [(x, y, z), (x - 0.02, y + 0.06, z - 0.02), (x - 0.02, -0.02, 2.80), (side(3), -0.034, 2.80), (side(3), -0.034, bz - 0.02), (side(3) + (slots[3] - side(3)) * 0.5, -0.055, bz - 0.15), (slots[3], -0.055, bz - 0.055), (slots[3], -0.055, bz + 0.004)], plug=True)
        # The far corner has a socket of its own; the garage goes by the flasher in its box, from one post over the gable to the other
        feed(h, [(R - 0.03, -0.085, 0.35), (R - 0.10, -0.035, 0.33), (R - 0.32, -0.034, 0.36), (R - 0.46, -0.034, 0.80), *[(u, v - 0.024, w) for u, v, w in down(h, R - 0.46, 0, 0.55)]])
        feed(h, [(-3.88, -1.285, 0.3), (-3.93, -1.24, 0.34), (-3.98, -1.234, 0.42), (-3.98, -1.234, 0.80), *[(u, v - 0.024, w) for u, v, w in down(h, -3.98, -1.2, 0.55)]])
        feed(h, [(-3.88, -1.285, 2.7), (-3.80, -1.36, 2.80), (-3.66, -1.66, 2.88), (-3.60, -1.72, 2.92)])
        feed(h, [(-9.42, -1.285, 2.7), (-9.50, -1.36, 2.80), (-9.64, -1.66, 2.88), (-9.70, -1.72, 2.92)])
    # The storm door, held back on its chain before the open one; no wreath: it would not have been straight
    storm = coat("#d2cebf")
    with h.at((-0.44, -0.03, 0), -101):
        z0, z1, mid, wide = floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.3)):
            m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
        if h.fine:
            for u, v in ((z0 + 0.3, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
            catch(h, wide - 0.033, -0.012, floor + 1.0)
            with h.at((wide - 0.033, 0.012, 0), 180):
                catch(h, 0, 0, floor + 1.0)
            a.solid_box(0, -0.03, wide, 0.03)
    for k, x in enumerate((3.0, 4.4, 5.8, 7.2)):  # four alike, planted with a tape measure
        bush(h, x, -0.62, 0.95, 0.9, 0.8, 2.6, seed=70 + k)
    bush(h, -2.55, -0.6, 1.0, 0.85, 0.8, 2.6, seed=75)
    pipe(h, r, 1.0, 5.7)
    pipe(h, r, 5.2, 5.5, 0.45, 0.065, cap=True)
    dish(h, (7.6, D / 2 + 1.4, float(r.deck(7.6, D / 2 + 1.4))))
    chimney(h, R - 0.02, R + 0.6, 3.6, 5.0, -0.3, 9.1, "brick_old", smoke=True)
    downspout(h, R - 0.2, -0.41, 5.85, 0.0)
    for x in (L + 0.1, R - 0.1):
        drain(h, r, x)
    drain(h, g, 5.88)
    if h.fine:
        a.floor([(-1.55, -1.5), (1.95, -1.5), (1.95, 0.0), (-1.55, 0.0)], floor + 0.02, "snow")
        for k in (1, 2):
            a.floor([(-0.75, -1.5 - 0.3 * k), (0.85, -1.5 - 0.3 * k), (0.85, -1.2 - 0.3 * k), (-0.75, -1.2 - 0.3 * k)], floor * (3 - k) / 3 + 0.02, "snow")
        a.solid_box(-9.45, -1.2, -3.9, 6.0)
        a.solid_box(R, 3.6, R + 0.6, 5.0)
        a.sound("hum", (-4.0, -1.3, 0.6))
        for x in (-1.4, 1.8):
            a.solid_circle((x, -1.42), 0.09)


def party(h: House) -> None:
    """Everybody was here a moment ago. The door stands open, the music is on, and somebody's coat took half the lights down on the way in.
    Below the roof only the outside: what stands behind the windows and the two open doors is `party_in`, built by tools/party/, whose paplan.py holds the same openings."""
    _m, a = h.m, h.a
    L, R, D, floor = -10.2, 9.4, 7.8, 0.35
    white = coat("#d9d5c8")
    r = roof(h, L - 0.3, R + 0.3, -0.65, D + 0.5, 2.96, 0.29, walls=(L, R, 0, D), slides=[(-0.3, 1.5, 0.6)])
    top = r.front

    def bare(*where: float, **more: object) -> Rect:
        """A window with nothing of ours behind it. It counts as the others do."""
        h.windows += 1
        return h.window(*where, sill_of=BRICK, behind="room", **more)  # type: ignore[arg-type]

    def stands_open(x: float, turn: float) -> None:
        """A storm door from its hinge at x, held back; the current wall lies at y 0."""
        storm, z0, z1, mid, wide = coat("#dcd8cc"), floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        with h.at((x, -0.03, 0), turn):
            for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.4)):
                h.m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
            if h.fine:
                for u, v in ((z0 + 0.4, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                    a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
                catch(h, wide - 0.033, -0.012, floor + 1.0)
                with h.at((wide - 0.033, 0.012, 0), 180):
                    catch(h, 0, 0, floor + 1.0)
                a.solid_box(0, -0.03, wide, 0.03)

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, BRICK):
        h.garage(-8.4 - L, 3.1, 2.1, cols=5, paint=coat("#cfcabb"))
        bare(-4.55 - L, floor + 1.0, 1.75, 1.1, SLIDE)
        # The front door stands open: a frame round it and the pane beside it, a sill, and the hole.
        x0, x1 = -0.455 - L, 0.825 - L
        h.way((x0, floor, x0 + 0.91, floor + 2.05))
        h.holes[-1] = (x0, floor, x1, floor + 2.05)
        ring(h.m, h.holes[-1], 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        h.m.box((x0, -0.05, floor - 0.03), (x1, 0.09, floor + 0.012), "trim", hue("#c4bfb2", "trim"), skip="kb")
        h.m.box((x0 + 0.91, 0.0, floor), (x0 + 0.96, 0.18, floor + 2.05), "trim", WHITE, skip="bt")
        h._sashes((x0 + 0.96, floor + 0.57, x1, floor + 2.05), "fix", (1, 4), WHITE)
        h.slab((x0 + 0.96, floor, x1, floor + 0.57), 0.03, [(x0 + 1.01, floor + 0.1, x1 - 0.05, floor + 0.49)], "trim", WHITE, 0.01)
        stands_open(0.44 - L, -83)
        lantern(h, -0.78 - L, floor + 1.62, much=0.9)
        number(h, "1600", 1.02 - L, floor + 1.75, 0.09)
        h.bell(-0.62 - L, floor + 1.15)
        bare(3.95 - L, floor + 0.5, 2.7, 1.5, PICTURE, shutters=white)
        bare(8.0 - L, floor + 1.0, 1.4, 1.0, SLIDE, shutters=white)
        h.strings = 272  # what hung inside went in with it; the strings outside keep their numbers
    for x0, y0, yaw, w in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w, -0.3, top, BRICK, tops=None if yaw == 180 else r.gable(D, turn=yaw < 0), patches=[] if yaw == 180 else [(0, 2.8, w, 9, "siding", hue("#d8d2c0", "siding"))]):
            if yaw == 180:
                bare(2.2, floor + 1.0, 1.4, 1.0, SLIDE)
                bare(6.0, floor + 0.5, 2.0, 1.45, DH2)
                bare(13.4, floor + 1.0, 1.4, 1.0, SLIDE)
                bare(17.8, floor + 0.86, 0.9, 0.9)  # the garage's
                way = (10.2 - 0.455, floor, 10.2 + 0.455, floor + 2.05)  # the garden door stands open as well
                h.way(way)
                ring(h.m, way, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
                h.m.box((way[0], -0.05, floor - 0.03), (way[2], 0.09, floor + 0.012), "trim", hue("#c4bfb2", "trim"), skip="kb")
                stands_open(way[2] - 0.015, -12)
            else:
                attic(h, r, w / 2 + (0.075 if yaw < 0 else -0.075), 0.55, 0.42)
            if yaw == 90:
                bare(5.4, floor + 1.0, 1.0, 1.0, SLIDE)
                meter(h, 2.6)
                vents(h, 3.6)
                tap(h, 1.1)
    with h.at((0, D, 0), 180):  # twenty people went down it tonight
        stoop(h, -0.05, 1.75, 0, 1.3, floor, 2, 0.32, mat="concrete", snow=0.03, solid=False)
    stoop(h, -1.35, 1.45, 0, 1.5, floor, 2, 0.32, mat="brick", snow=0.022, solid=False)
    mat(h, 0, -0.35, floor + 0.01, tint=hue("#8a2018", "wool"))
    for x in (-1.25, 1.35):
        post(h, x, -0.5, floor, 2.81, 0.1)
    # The gutter's lights: whole on the right; on the left they have come off past the kitchen and lie where they fell.
    string(h, eave(r, 1.0, R + 0.2), "c9", EAVE, neat=0.35, count=17, tag="right", tail=0.5)
    y, z = r.y0 - 0.18, r.z - 0.115
    string(h, [(L - 0.2, y, z), (-3.7, y, z)], "c9", EAVE, neat=0.35, tag="left", tail=0, whole=True)
    mains(h, (1.0, y, z), 1.55, r.z - 0.145, 0, 0.62)
    fallen(h, [(-3.7, y, z), (-3.35, y, 2.45), (-3.0, y - 0.02, 1.7), (-2.75, y - 0.03, 0.95), (-2.62, y - 0.1, 0.35), (-2.45, y - 0.3, 0.06), (-1.9, y - 0.75, 0.04), (-2.3, y - 1.25, 0.05), (-3.2, y - 1.2, 0.04), (-3.7, y - 0.8, 0.05)], tag="down")
    for k, (x, w, t) in enumerate(((-6.0, 1.1, 0.75), (-3.0, 1.0, 0.7), (2.35, 1.3, 0.8), (5.55, 1.35, 0.8), (7.35, 1.15, 0.95), (8.65, 1.0, 0.85))):
        lit = {"kind": "mini", "n": 50, "space": 0.11, "colors": ("red", "green", "amber", "blue")} if k in (2, 3) else None
        bush(h, x, -0.62, w, w * 0.8, t, 2.4, lights=lit, seed=80 + k)
    chimney(h, 3.52, 4.38, 3.75, 4.6, 3.8, 5.4, smoke=True)
    pipe(h, r, -5.0, 5.0, 0.35, 0.05)
    pipe(h, r, -2.05, 4.5, 0.45, 0.065, cap=True)
    pipe(h, r, 7.6, 5.4, 0.1, 0.1, cap=True, warm=False)
    downspout(h, L + 0.1, -0.71, 2.86, 0.0)
    downspout(h, R - 0.1, -0.71, 2.86, 0.0)
    for x in (L + 0.1, R - 0.1):
        drain(h, r, x)
    icicles(h, [(-1.4, 0.9)], -0.765, 2.87, "p", 0.25)
    if h.fine:
        for x0, x1, y0, y1, z in ((-1.35, 1.45, -1.5, 0.0, floor), (-1.35, 1.45, -1.82, -1.5, floor / 2), (-1.75, 0.05, D, D + 1.3, floor), (-1.75, 0.05, D + 1.3, D + 1.62, floor / 2)):
            a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z + 0.02, "snow")
        a.sound("music", (3.9, 0.5, 1.6))


def grandmother(h: House) -> None:
    """A white cape with green shutters. The tree came out of its box for the thirtieth time; its bubble lights still work. Upstairs lamps are on in both the rooms that are kept ready.
    Only the outside: what stands behind its windows and the open door, upstairs too, is `grandmother_in`, built by tools/gran/, whose gplan.py and gup.py hold the same openings."""
    m, a = h.m, h.a
    L, R, D, floor = -4.7, 5.1, 7.3, 0.48
    white, green = ("siding", hue("#e6e3d8", "siding")), coat("#41694f")
    r = roof(h, L - 0.14, R + 0.14, -0.3, D + 0.3, 3.05, 0.92, walls=(L, R, 0, D), cut=[(x - 0.6, x + 0.6, 0.72, 2.32) for x in (-2.35, 2.75)])  # one looks out through the dormers
    top = r.front
    g = gable_front(h, -9.25, -5.95, 2.3, 8.0, 2.6, 0.62, (-9.05, -6.15, 2.6, 7.8), rakes=(True, True))

    def bare(*where: float, **more: object) -> None:
        """A window with a room of `grandmother_in` behind it."""
        h.window(*where, behind="room", **more)  # type: ignore[arg-type]
        h.windows += 1

    with h.wall((L, 0, 0), 0, R - L, -0.3, top, white, patches=[(0, -0.3, R - L, 0.32, *OLD)], corners=WHITE, corner_from=0.32):
        h.window(7.6, floor + 0.55, 1.9, 1.5, DH2, (3, 2), trim=0.085, shutters=green, behind="room")
        h.strings = 174  # the living room's and the tree's went in with them; the strings outside keep their numbers
        bare(1.25, floor + 0.7, 0.92, 1.4, grid=(3, 2), trim=0.085, shutters=green, shutter=0.28)
        bare(3.2, floor + 0.7, 0.92, 1.4, grid=(3, 2), trim=0.085, shutters=green, shutter=0.28)
        # The front door stands open: a frame, a sill, and the hole.
        way = (4.7 - 0.455, floor, 4.7 + 0.455, floor + 2.05)
        h.way(way)
        ring(m, way, 0.12, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((way[0], -0.04, floor - 0.03), (way[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        lantern(h, 5.5, floor + 1.62, much=0.6)
        number(h, "1476", 5.38, floor + 2.0, 0.08)
        h.bell(5.33, floor + 1.15)
        newspaper_box(h, 5.66, floor + 0.98)
    for x0, y0, yaw, w_ in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w_, -0.3, top, white, patches=[(0, -0.3, w_, 0.32, *OLD)], tops=None if yaw == 180 else r.gable(D, turn=yaw < 0), corners=WHITE):
            if yaw == 180:
                bare(2.0, floor + 0.8, 0.9, 1.25, grid=(3, 2))
                bare(7.4, floor + 1.05, 1.0, 1.0, grid=(3, 1))
                way_out(h, 4.8, floor)
                behind.tub(h, 3.35, 1.55)
                behind.dial(h, 6.5, floor + 1.62)
                lantern(h, 5.62, floor + 1.62, much=0.38, tint=behind.ZINC)
            else:
                if yaw < 0:
                    bare(w_ / 2, 3.8, 0.8, 1.1, grid=(3, 2), shutters=green)
                    h.strings += 1  # one hung in the box behind it; the strings outside keep their numbers
                bare(w_ / 2 + (1.5 if yaw > 0 else -1.5), floor + 0.8, 0.85, 1.25, grid=(3, 2))
                if yaw < 0:
                    attic(h, r, w_ / 2, 0.45, 0.6)
                    meter(h, 6.0)
                    vents(h, 4.6)
                    tap(h, 1.0)
    # Two dormers, both lit; the right one more.
    for x in (-2.35, 2.75):
        half, _zf, zt = 0.68, 3.95, 5.1
        y0, first = 0.7, len(m.faces)
        d = gable_front(h, x - half - 0.16, x + half + 0.16, y0 - 0.16, 4.0, zt + 0.12, 0.75, (x - half, x + half, y0, 3.5), gutters=(False, False), rakes=(True, False), thick=0.13, fascia=0.11)
        with h.wall((x - half, y0, 0), 0, 2 * half, 3.4, 6, white, tops=peak(d, 2 * half), corners=WHITE, corner_from=3.4):
            bare(half, 4.02, 0.78, 1.02, grid=(3, 2), trim=0.075)
        for s in (-1, 1):
            with h.wall((x + s * half, y0 if s > 0 else 3.4, 0), 90 * s, 2.7, 3.4, zt + 0.1, white):
                pass
        outdoors(m, first, r)
    # A small porch roof on two posts.
    n = gable_front(h, -1.05, 1.05, -1.35, 0.6, 2.98, 0.5, (-0.9, 0.9, -1.15, 0.4), gutters=(False, False), rakes=(True, False), thick=0.13)
    with h.wall((-0.9, -1.15, 0), 0, 1.8, 2.72, 4, white, tops=peak(n, 1.8)):
        pass
    m.poly([(-0.9, 0, 2.74), (0.9, 0, 2.74), (0.9, -1.15, 2.74), (-0.9, -1.15, 2.74)], "trim", WHITE)
    for x in (-0.9, 0.8):
        m.box((x, -1.14, 2.72), (x + 0.1, 0, 3.1), "trim", WHITE, skip="t")
    for x in (-0.84, 0.84):
        post(h, x, -1.08, floor, 2.73, 0.11)
    noses = stoop(h, -1.0, 1.0, 0, 1.2, floor, 3, 0.29, solid=False)  # one walks up it
    mat(h, 0, -0.35, floor + 0.03, tint=hue("#4c3a24", "wool"))
    for x in (-0.92, 0.92):
        rail(h, [(x, noses[0][0] + 0.06, floor), (x, noses[-1][0] + 0.08, noses[-1][1])], 0.8, posts=True)
    # A one-car garage at the back of the drive, shut since the car was sold.
    with h.wall((-9.05, 2.6, 0), 0, 2.9, -0.3, 4, white, tops=peak(g, 2.9), corners=WHITE):
        h.garage(1.45, 2.4, 2.02, cols=4, rows=4, paint=coat("#d5d1c4"), windows=True)
        attic(h, g, 1.45, 0.36, 0.36)
    for x0, y0, yaw in ((-6.15, 2.6, 90), (-9.05, 7.8, -90)):
        with h.wall((x0, y0, 0), yaw, 5.2, -0.3, g.z - g.fascia + 0.03, white, corners=WHITE):
            pass
    with h.wall((-6.15, 7.8, 0), 180, 2.9, -0.3, 4, white, tops=peak(g, 2.9), corners=WHITE):
        attic(h, g, 1.45, 0.36, 0.36)
    back_stoop(h, R - 5.4, R - 4.2, D, floor, 2, used=True)
    with h.at((R, D, 0), 180):
        behind.dishes(h, 5.05, -0.78, floor + 0.03)
    faded = ("red", "green", "amber", "orange", "white")
    string(h, eave(r, L, -1.15), "c7", EAVE, faded, neat=0.55, tag="left", dead=0.05, wrong=0.2, tail=0, whole=True)
    string(h, eave(r, 1.15, R), "c7", EAVE, faded, neat=0.55, tag="right", dead=0.05, wrong=0.2, tail=0.45)
    string(h, rake_line(n, -1.05, 1.05, -1.42), "c7", 0.42, faded, neat=0.5, tag="porch", wrong=0.1, tail=0.2, slump=0.03)
    y, z = r.y0 - 0.18, r.z - 0.115
    mains(h, (L, y, z), L + 0.22, r.z - 0.145, 0, 0.55)
    mains(h, (1.15, y, z), 1.32, r.z - 0.145, 0, 0.6)
    feed(h, [(-1.15, y, z), (-1.09, y - 0.14, z - 0.03), (-1.08, -1.25, 2.9), (-1.05, -1.465, 2.89)])
    for x in (-0.84, 0.84):
        garland(h, [(x + 0.075 * math.cos(t * 1.05), -1.08 + 0.075 * math.sin(t * 1.05), floor + 0.15 + t * 0.07) for t in range(30)], 0.03, tag=f"post{x}")
    # The storm door, held back on its chain; the wreath hangs on the red door behind it, which stands open into the hall (tools/gran/gwalls.py, `front`).
    storm = coat("#dedacd")
    with h.at((-0.44, -0.03, 0), -101):
        z0, z1, mid, wide = floor + 0.03, floor + 2.02, floor + 0.87, 0.88
        for q in ((0, z0, 0.065, z1), (wide - 0.065, z0, wide, z1), (0.065, z1 - 0.065, wide - 0.065, z1), (0.065, mid - 0.03, wide - 0.065, mid + 0.03), (0.065, z0, wide - 0.065, z0 + 0.4)):
            m.box((q[0], -0.012, q[1]), (q[2], 0.012, q[3]), *storm)
        if h.fine:
            for u, v in ((z0 + 0.4, mid - 0.03), (mid + 0.03, z1 - 0.065)):
                a.pane.poly([(0.065, 0, u), (wide - 0.065, 0, u), (wide - 0.065, 0, v), (0.065, 0, v)], "glass_dark")
            catch(h, wide - 0.033, -0.012, floor + 1.0)
            with h.at((wide - 0.033, 0.012, 0), 180):
                catch(h, 0, 0, floor + 1.0)
            a.solid_box(0, -0.03, wide, 0.03)
    with h.at((-0.433, 0.158, 0), 97), h.at((0.44, -0.004, 0)):
        wreath(h, 0, floor + 1.18, -0.02, 0.2)
    for k, (x, w_, t) in enumerate(((-4.15, 1.05, 1.0), (-2.7, 1.1, 0.75), (-1.45, 0.75, 0.65), (1.5, 0.75, 0.62), (4.75, 0.95, 0.95))):
        lit = {"kind": "c7", "n": 15, "colors": faded, "low": -5} if k in (0, 4) else None
        bush(h, x, -0.6, w_, w_ * 0.85, t, 2.3, lights=lit, seed=90 + k)
    chimney(h, R - 0.02, R + 0.55, 3.0, 4.3, -0.3, 7.7, "brick_old", smoke=True)
    pipe(h, r, 0.2, 5.4)
    downspout(h, L + 0.08, -0.36, 2.95, 0.0)
    for x in (L + 0.08, R - 0.08):
        drain(h, r, x)
    drain(h, g, 7.68)
    drain(h, g, 7.68, front=True)
    icicles(h, [(-3.6, -2.0)], -0.415, 2.96, "g", 0.2)
    if h.fine:
        for z, y0, y1 in ((floor, -1.2, 0.0), (floor * 2 / 3, -1.49, -1.2), (floor / 3, -1.78, -1.49)):
            a.floor([(-1.0, y0), (1.0, y0), (1.0, y1), (-1.0, y1)], z + 0.02, "snow")
        a.solid_box(-9.05, 2.6, -6.15, 7.8)
        a.solid_box(R, 3.0, R + 0.55, 4.3)
        a.sound("clock", (3.0, 1.0, 1.6))


def den(h: House) -> None:
    """He pulled the plug on the gutter at midnight and went down to the film. It has run out, the set is still on; upstairs she left two lamps low."""
    _m, a = h.m, h.a
    L, S, R, D = -8.7, 1.85, 8.1, 7.9
    brown = ("siding_wide", hue("#8c7a60", "siding_wide", 0.2))
    trim, dark_ = hue("#b9ab90"), coat("#77604c")
    up, floor = 1.38, 1.6
    r = roof(h, L - 0.35, S + 0.35, -0.55, D + 0.55, 4.35, 0.36, walls=(L, S, 0, D), trim=trim)
    g = roof(h, S - 0.05, R + 0.35, 0.05, 7.1, 2.98, 0.36, walls=(S, R, 0.5, 6.7), trim=trim)
    top = r.front
    shut = {"behind": "curtain", "much": 0.0}
    with h.wall((L, 0, 0), 0, S - L, -0.3, top, brown, patches=[(0, -0.3, S - L, up, *OLD)], corners=trim, corner_from=up):
        h.ledge(0, 7.75, up, "brick_old")
        # Down there: a wide low window just over the snow.
        w = h.window(2.6, 0.42, 1.9, 0.78, SLIDE, trim=0.06, tint=trim, behind="room")
        h.room("den", 0.25, 5.35, 4.0, -0.72, 1.36, [w], preset="den", name="den", lit=("tv",), tv="game", tree="none", lights="blue", wall="blue", carpet="grey", curtains="none", tale="bicycle")
        if h.fine:  # the only light in the house: a large old set with the contrast up
            for b in a.bulbs:  # the string along the panelling is off too
                b["dead"] = True
            for lamp in a.lamps:
                lamp["much"] = round(lamp["much"] * 1.6, 3)
        h.window(6.4, 0.42, 1.2, 0.78, SLIDE, trim=0.06, tint=trim, behind="dark", much=0)
        k = h.window(2.6, floor + 0.62, 2.5, 1.35, PICTURE, tint=trim, shutters=dark_, behind="room")
        h.room("weekend", 0.25, 5.1, 3.7, floor, floor + 2.44, [k], seed=100, name="kitchen", far=2600)
        h.window(6.35, floor + 0.85, 1.2, 1.1, SLIDE, tint=trim, shutters=dark_, behind="blind", much=0.08, tilt=52, down=0.7, thing="bear", part="poster", paper="blue")
        h.door(8.7, 0.32, coat("#8a4a1c"), style="six", sides=(1,), side=0.34, transom=0.4, trim_tint=trim, hall=0)
        lantern(h, 7.98, 2.0, much=0, tint=BLACK)
        number(h, "1472", 7.72, 2.42, 0.1, tint=BLACK)
        h.bell(8.06, 1.42)
    with h.wall((S, 0.5, 0), 0, R - S, -0.3, g.front, brown, patches=[(0, -0.3, R - S, 0.55, *OLD)], corners=trim, corner_from=0.55, ends="r"):
        h.garage(5.0 - S, 4.88, 2.13, cols=8, paint=coat("#a3937a"), trim=trim)
        lantern(h, 5.88, 1.75, much=0, tint=BLACK, tall=0.3)
    with h.wall((R, 0.5, 0), 90, 6.2, -0.3, 3, brown, tops=g.gable(6.2, 0.5), corners=trim):
        meter(h, 3.2)
        attic(h, g, 3.075, 0.5, 0.45)
        h.quoin("l", 0.55, OLD, 6.2)
    with h.wall((R, 6.7, 0), 180, R - S, -0.3, g.front, brown, corners=trim, ends="l"):
        h.door(4.6, 0.05, coat("#a3937a"), hall=0)
    for x0, y0, yaw, w_ in ((S, 0, 90, D), (L, D, -90, D), (S, D, 180, S - L)):
        with h.wall((x0, y0, 0), yaw, w_, -0.3, top, brown, patches=[(0, -0.3, w_, up, *OLD)], tops=None if yaw == 180 else r.gable(D, turn=yaw < 0), corners=trim, corner_from=up):
            if yaw == 180:
                h.window(2.2, floor + 0.85, 1.2, 1.1, SLIDE, tint=trim, **shut)
                h.window(5.6, floor + 0.03, 1.9, 2.02, SLIDE, tint=trim, snow=0, behind="curtain", much=0.09)  # the glass door to the deck
                h.window(8.8, floor + 0.85, 1.2, 1.1, SLIDE, tint=trim, **shut)
                vents(h, 3.6, 0.6)
            elif yaw > 0:
                attic(h, r, w_ / 2, 0.55, 0.42)
            else:
                h.window(2.4, floor + 0.85, 1.0, 1.1, SLIDE, tint=trim, behind="curtain", much=0.08)
                h.window(2.4, 0.5, 1.0, 0.6, SLIDE, tint=trim, trim=0.05, behind="dark", much=0)
    deck(h, -5.6, -1.8, D, 1.9, floor - 0.05)
    stoop(h, -0.95, 1.15, 0, 1.2, 0.3, 2, 0.3, mat="brick_old", snow=0.07)
    rail(h, [(-0.88, -0.05, 0.3), (-0.88, -1.15, 0.3)], tint=hue("#4a3a2e", "metal"))
    # The lights are up, and off: he pulled the plug at midnight and went down to the film.
    string(h, eave(r, L - 0.25, S + 0.3), "c9", EAVE, neat=0.45, dead=1.0, tag="eave", tail=0.6)
    string(h, eave(g, S + 0.4, R + 0.3), "c9", EAVE, neat=0.45, dead=1.0, tag="garage", tail=0.3)
    mains(h, (L - 0.25, r.y0 - 0.18, r.z - 0.115), L + 0.25, r.z - 0.145, 0, 0.62, ledge=up, out=True)
    mains(h, (S + 0.4, g.y0 - 0.18, g.z - 0.115), S + 0.21, g.z - 0.145, 0.5, 0.75, out=True)
    for k, (x, w_, d_, t) in enumerate(((-7.9, 1.15, 0.95, 1.0), (-4.05, 0.85, 0.75, 0.62), (-2.35, 1.5, 1.0, 1.15), (-1.3, 0.6, 0.65, 0.55))):
        bush(h, x, -0.62, w_, d_, t, 2.2, lights={"n": 18, "dead": 1.0, "low": -5} if k == 2 else None, seed=100 + k)
    chimney(h, L - 0.55, L + 0.02, 2.9, 4.2, -0.3, 7.25, "brick_old", smoke=False)
    pipe(h, r, -3.0, 5.6)
    pipe(h, r, -0.5, 5.2, 0.45, 0.065, cap=True)
    downspout(h, L + 0.1, -0.61, 4.25, 0.0, tint=trim)
    downspout(h, R - 0.1, -0.01, 2.88, 0.5, tint=trim)
    for x in (L + 0.1, S - 0.1):
        drain(h, r, x, tint=trim)
    drain(h, g, R - 0.1, tint=trim)
    icicles(h, [(-6.2, -3.6)], -0.665, 4.26, "d", 0.34)
    antenna(h, (-3.4, D / 2, r.ridge), 1.6)
    if h.fine:
        a.solid_box(L, 0, S, D)
        a.solid_box(S, 0.5, R, 6.7)
        a.solid_box(L - 0.55, 2.9, L, 4.2)
        a.sound("tv", (-6.1, 0.3, 0.8))


def dinner(h: House) -> None:
    """The table is laid for ten and the candles are lit. A wreath at every window, white lights on the two cones by the door, nothing anybody could call too much."""
    m, a = h.m, h.a
    L, R, D, floor = -6.7, 7.0, 8.4, 0.72
    black, dusk = coat("#2b3236"), coat("#4c585e")
    r = roof(h, L - 0.4, R + 0.4, -0.45, D + 0.45, 6.35, 0.55, hips=(True, True), walls=(L, R, 0, D), fascia=0.2)
    top = r.front
    xs = (1.45, 3.95, 6.85, 9.75, 12.25)
    lace = hue("#efe6cf", "curtain")
    big: dict = {"grid": (3, 2), "trim": 0.09, "shutters": dusk, "sill_of": ("concrete", (0.85, 0.83, 0.78, 0))}
    with h.wall((L, 0, 0), 0, R - L, -0.3, top, BRICK):
        # The table stands square behind the second window.
        q = h.window(xs[1], floor + 0.55, 1.0, 1.7, behind="room", **big)
        h.room("dining", 2.08, 5.72, 4.6, floor, floor + 2.6, [q], preset="ten", name="dining", curtains="none", tale="grace", without=("candle",))
        h.drape(q[0] - 0.05, q[0] + 0.27, q[1] - 0.1, q[3] + 0.04, 0.23, hue("#7a1f22", "curtain"), tie=-1)
        h.drape(q[2] - 0.27, q[2] + 0.05, q[1] - 0.1, q[3] + 0.04, 0.23, hue("#7a1f22", "curtain"), tie=1)
        h.window(xs[0], floor + 0.55, 1.0, 1.7, behind="tied", much=0.09, cloth=lace, pad=(0.3, 0.35, 0.1, 0.25), **big)
        h.window(xs[3], floor + 0.55, 1.0, 1.7, behind="tied", much=0.09, cloth=lace, part="gallery", **big)
        h.window(xs[4], floor + 0.55, 1.0, 1.7, behind="tied", much=0.09, cloth=lace, part="shelf", **big)
        for k, x in enumerate(xs):
            h.window(x, 4.2, 0.95, 1.45, behind="tied" if k != 2 else "curtain", much=(0.08, 0.09, 0.09, 0, 0.08)[k], cloth=lace, part=("wardrobe", "tiles", "gallery", "door", "shelf")[k], **big)
        for x in xs:
            for z0 in ((floor + 2.25, 5.65) if x != xs[2] else (5.65,)):  # a flat arch with its keystone
                m.box((x - 0.62, -0.025, z0 + 0.109), (x + 0.62, 0, z0 + 0.31), "brick", (0.44, 0.42, 0.42, 0), skip="k")
                m.box((x - 0.07, -0.05, z0 + 0.104), (x + 0.07, 0, z0 + 0.35), "concrete", (0.85, 0.83, 0.78, 0), skip="k")
            if x != xs[2]:
                wreath(h, x, floor + 1.55, 0.0, 0.17, thick=0.042, hang=floor + 2.26)
        h.door(6.7, floor + 0.02, coat("#101614"), sides=(-1, 1), side=0.32, transom=0.36, trim=0.13, hall=0.32)
        wreath(h, 6.7, floor + 1.52, 0.02, 0.26, lights={"n": 24, "colors": ("white",)})
        h.bell(7.72, floor + 1.2)
        for x in (4.95, 8.45):
            lantern(h, x, floor + 1.75, much=0.65, tint=hue("#9a742f", "metal"), tall=0.42)
        # Dentils under the cornice.
        m.box((0, -0.07, top - 0.2), (R - L, 0, top - 0.03), "trim", WHITE, skip="klr")
        if h.fine:
            for k in range(round((R - L) / 0.24)):
                m.box((0.06 + k * 0.24, -0.12, top - 0.14), (0.17 + k * 0.24, -0.07, top - 0.03), "trim", WHITE, skip="kt")
    for x0, y0, yaw, w_ in ((R, 0, 90, D), (L, D, -90, D), (R, D, 180, R - L)):
        with h.wall((x0, y0, 0), yaw, w_, -0.3, top, BRICK):
            if yaw == 180:
                for x in (2.0, 5.0, 8.7, 11.7):
                    h.window(x, 4.2, 0.95, 1.45, behind="tied", much={2.0: 0.08, 5.0: 0.09}.get(x, 0), cloth=lace, **big)
                h.window(2.4, floor + 1.0, 1.7, 1.1, DH2, (3, 1), sill_of=BRICK, behind="curtain", much=0.12, cloth=hue("#f2e2b4", "curtain"))
                h.door(6.4, floor + 0.02, black, style="fan", hall=0.15)
                h.window(10.6, floor + 0.55, 1.0, 1.7, behind="tied", much=0.1, cloth=lace, **big)
                vents(h, 4.2, 0.45)
            elif yaw < 0:  # the side door on the drive
                h.door(2.0, floor + 0.02, black, style="six", hall=0.0)
                lantern(h, 2.8, floor + 1.7, much=0.5, tint=BLACK)
                h.window(2.0, 4.2, 0.95, 1.45, behind="tied", much=0.08, cloth=lace, depth=1.0, **big)
                meter(h, 0.7)
            else:
                h.window(6.0, 4.2, 0.95, 1.45, behind="tied", much=0, cloth=lace, **big)
                h.window(6.0, floor + 0.55, 1.0, 1.7, behind="tied", much=0.09, cloth=lace, **big)
    # Portico: four round columns under a flat roof with a white rail.
    noses = stoop(h, -1.75, 1.75, 0, 1.45, floor, 4, 0.28, steps=(-1.0, 1.0), top="concrete", snow=0.04)
    for x in (-1.5, 1.5):
        post(h, x, -1.22, floor, 3.42, 0.24, round_=True)
        post(h, x, -0.1, floor, 3.42, 0.2, round_=True)
    m.box((-1.78, -1.48, 3.42), (1.78, 0, 3.72), "trim", WHITE, skip="k")
    m.box((-1.9, -1.6, 3.72), (1.9, 0, 3.84), "trim", WHITE, skip="k")
    heap(h, -1.9, 1.9, -1.6, 0, 3.84, 0.16, 0.03, 0.5)
    rail(h, [(-1.7, -0.06, 3.84), (-1.7, -1.42, 3.84), (1.7, -1.42, 3.84), (1.7, -0.06, 3.84)], 0.5, kind="wood", snow=0.05, solid=False)
    mat(h, 0, -0.4, floor + 0.03, tint=hue("#23262a", "wool"))
    for x in (-0.95, 0.95):
        rail(h, [(x, noses[0][0] + 0.02, floor), (x, noses[-1][0] + 0.06, noses[-1][1])])
    # The portico's line of white bulbs, and the cones.
    string(h, [(-1.88, -0.1, 3.72), (-1.9, -1.65, 3.72), (1.9, -1.65, 3.72), (1.88, -0.1, 3.72)], "c7", 0.38, ("white",), neat=0.85, wrong=0, dead=0.04, tag="portico", tail=0, slump=0.02)
    feed(h, [(-1.88, -0.1, 3.72), (-1.84, -0.03, 3.62), (-1.81, -0.008, 3.52), (-1.81, -0.008, 3.36), (-1.65, -0.008, 3.3), (-1.65, -0.008, 1.12), (-1.88, -0.008, 1.02), *down(h, -1.88, 0, 0.5)])
    white = {"kind": "mini", "n": 60, "space": 0.1, "colors": ("white",), "wrong": 0, "spread": 150, "high": 80}
    for k, x in enumerate((-1.5, 1.5)):
        with h.at((0.2 if k else -0.2, 0, 0)):  # clear of the rails, its lights with it
            bush(h, x, -1.95, 0.8, 0.8, 1.75, 1.5, lights=white, seed=110 + k)
    for k, (x, w_) in enumerate(((-6.0, 1.45), (-4.35, 1.5), (4.35, 1.5), (6.0, 1.45))):  # box, clipped square
        bush(h, x, -0.6, w_, 0.85, 0.72, 5, seed=115 + k, shoots=0.6)
    back_stoop(h, R - 7.0, R - 5.8, D, floor, 4, rails=(-1, 1))
    with h.at((L, D - 2.0, 0), -90):
        noses = stoop(h, -0.7, 0.7, 0, 0.95, floor, 4, 0.26)
        for x in (-0.64, 0.64):
            rail(h, [(x, -0.03, floor), (x, noses[0][0] + 0.04, floor), (x, noses[-1][0] + 0.06, noses[-1][1])])
    for x0 in (L + 0.5, R - 1.5):
        chimney(h, x0, x0 + 1.0, 4.0, 4.7, 6.6, 9.4, flues=2, smoke=x0 < 0)
    pipe(h, r, 1.0, 6.4)
    downspout(h, L + 0.1, -0.51, 6.25, 0.0)
    downspout(h, R - 0.1, -0.51, 6.25, 0.0)
    for x in (L + 0.1, R - 0.1):
        drain(h, r, x)
    if h.fine:
        a.solid_box(L, 0, R, D)
        a.sound("clock", (-4.0, 2.0, 1.9))


def ladder(h: House) -> None:
    """Someone was up there a moment ago. The string runs along the gutter as far as an arm reaches from the ladder, and the rest of it hangs where he let go.
    Only the outside: what stands behind these windows and the open door is `ladder_in`, built by tools/home/, whose layout.py holds the same openings."""
    m, a = h.m, h.a
    L, S, R, D, floor = -9.0, 3.9, 9.6, 7.6, 0.38
    sage = ("siding", hue("#b7c0a6", "siding"))
    plum = coat("#46262a")
    r = roof(h, L - 0.3, S + 0.35, -0.55, D + 0.5, 2.98, 0.33, walls=(L, S, 0, D), gutters=[(L - 0.3, S - 0.35)], slides=[(-7.3, 1.3, 0.5)])
    g = gable_front(h, S - 0.4, R + 0.4, -1.5, D - 0.03, 2.92, 0.48, (S, R, -1.1, D - 0.3), rakes=(True, True), gutters=(False, True))
    # The ridge runs on into the garage's roof: narrower there, so that its eaves stay indoors.
    roof(h, S - 1.6, 6.5, 0.6, 6.95, 2.965 + 0.33 * 1.15, 0.33, walls=(S - 1.0, 6.4, 0.9, 6.7), rakes=(False, False), gutters=[], back_gutter=False, frieze=0)
    top = r.front
    with h.wall((L, 0, 0), 0, S - L, -0.3, top, sage, patches=[(0, -0.3, S - L, 0.85, *BRICK)], corners=WHITE, corner_from=0.85, ends="l"):
        h.ledge(0, 8.3, 0.85)
        h.ledge(9.7, S - L, 0.85)
        h.window(1.6, floor + 1.0, 1.35, 1.0, SLIDE, shutters=plum, behind="room")
        h.window(3.75, floor + 1.0, 1.0, 1.0, SLIDE, behind="room")
        h.window(6.55, floor + 0.55, 2.4, 1.45, PICTURE, shutters=plum, behind="room")
        # The front door stands open: a frame, a sill, and the hole.
        way = (9.0 - 0.455, floor, 9.0 + 0.455, floor + 2.05)
        h.way(way)
        ring(m, way, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((way[0], -0.04, floor - 0.03), (way[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        lantern(h, 9.8, floor + 1.62, much=0.95)
        number(h, "1636", 9.68, floor + 1.98, 0.085)
        h.bell(9.62, floor + 1.15)
        h.window(11.5, floor + 0.95, 1.2, 1.1, behind="room")
    with h.wall((S, -1.1, 0), 0, R - S, -0.3, 5, sage, patches=[(0, -0.3, R - S, 0.85, *BRICK)], tops=peak(g, R - S), corners=WHITE, corner_from=0.85):
        h.garage(6.8 - S, 4.6, 2.13, cols=8, paint=coat("#d8d6c4"))
        attic(h, g, (R - S) / 2, 0.55, 0.5)
        for x in (0.3, 5.4):
            lantern(h, x, 1.75, much=0, tint=BLACK, tall=0.3)
    side = g.z - g.fascia + 0.03
    with h.wall((R, -1.1, 0), 90, D + 0.8, -0.3, side, sage, corners=WHITE):
        meter(h, 5.6)
        vents(h, 6.4)
        h.quoin("l", 0.85, BRICK, D + 0.8)
    with h.wall((S, 0, 0), -90, 1.1, -0.3, side, sage, patches=[(0, -0.3, 1.1, 0.85, *BRICK)], corners=WHITE, corner_from=0.85, ends="r"):
        pass
    with h.wall((R, D - 0.3, 0), 180, R - S, -0.3, 5, sage, tops=peak(g, R - S), corners=WHITE):
        h.door(3.0, 0.05, coat("#d8d4c8"), hall=0)
        attic(h, g, (R - S) / 2, 0.55, 0.5)
    with h.wall((S + 0.005, D - 0.3, 0), 90, 0.3, -0.3, top, sage):
        pass
    with h.wall((S, D, 0), 180, S - L, -0.3, top, sage, corners=WHITE):
        h.window(2.2, floor + 1.05, 1.1, 1.0, behind="room")
        # The kitchen door stands open too: somebody has gone out to the moon.
        back = (4.8 - 0.455, floor, 4.8 + 0.455, floor + 2.05)
        h.way(back)
        ring(m, back, 0.09, -0.03, 0.0, "trim", WHITE, inner=0.09, grow=True)
        m.box((back[0], -0.04, floor - 0.03), (back[2], 0.09, floor + 0.012), "metal", hue("#8a7a58", "metal"), skip="kb")
        behind.broom(h, 3.72, 0.03)
        behind.hose(h, 6.16, 0.95)
        tap(h, 6.5, 0.62)
        lantern(h, 5.64, floor + 1.62, much=0, tint=behind.ZINC)
        for x in (7.4, 11.4):
            h.window(x, floor + 1.0, 1.2, 1.0, SLIDE, behind="room")
    with h.wall((L, D, 0), -90, D, -0.3, top, sage, tops=r.gable(D, turn=True), corners=WHITE):
        h.window(3.775, floor + 1.0, 0.7, 1.0, behind="room")
        h.quoin("r", 0.85, BRICK, D)
        attic(h, r, D / 2, 0.55, 0.42)
    back_stoop(h, S - 5.5, S - 4.1, D, floor, 2, used=True)
    stoop(h, -0.9, 0.9, 0, 1.25, floor, 2, 0.32)
    mat(h, 0, -0.35, floor + 0.03, tint=hue("#5a4028", "wool"), under=True)
    rail(h, [(-0.84, -0.05, floor), (-0.84, -1.2, floor)])
    # From the garage leftward, neat at first; it stops at the ladder.
    y, z = r.y0 - 0.18, r.z - 0.115
    string(h, rake_line(g, S - 0.35, R + 0.35, -1.56), "c9", EAVE, neat=0.5, tag="gable", tail=0.1)
    string(h, [(S - 0.5, y, z), (-3.62, y, z)], "c9", EAVE, neat=0.45, tag="eave", tail=0, whole=True)
    feed(h, [(S - 0.35, -1.605, g.z - 0.09), (S - 0.42, -1.2, 2.84), (S - 0.5, y, z)])
    mains(h, (S - 0.5, y, z), 1.35, r.z - 0.145, 0, 0.6, ledge=0.85)
    fallen(h, [(-3.62, y, z), (-3.86, y - 0.02, 2.5), (-4.05, y - 0.03, 1.8), (-4.1, y - 0.05, 1.1), (-4.08, y - 0.12, 0.45), (-3.95, y - 0.3, 0.07), (-3.4, y - 0.72, 0.04), (-2.85, y - 0.62, 0.05), (-2.6, y - 0.85, 0.05), (-2.65, y - 0.95, 0.16)], tag="ladder")
    for k, (x, w_, t) in enumerate(((-8.3, 1.15, 0.95), (-6.6, 1.2, 0.7), (-1.35, 0.8, 0.72), (1.45, 0.85, 0.8), (2.9, 1.15, 0.7))):
        lit = {"n": 14, "low": -5} if k in (3, 4) else None
        bush(h, x, -0.6, w_, w_ * 0.82, t, 2.4, lights=lit, seed=120 + k)
    pipe(h, r, -5.4, 5.4)
    pipe(h, r, -1.2, 5.1, 0.45, 0.065, cap=True)
    chimney(h, -2.6, -1.9, 5.0, 5.7, 3.4, 5.35, smoke=True)  # the furnace's
    downspout(h, L + 0.1, -0.61, 2.88, 0.0)
    drain(h, r, L + 0.1)
    drain(h, g, D - 0.45, front=True)
    icicles(h, [(-8.0, -6.6)], -0.665, 2.89, "l", 0.25)
    if h.fine:
        a.solid_box(S, -1.1, R, D - 0.3)
        a.floor([(-0.9, -1.25), (0.9, -1.25), (0.9, 0.0), (-0.9, 0.0)], floor + 0.02, "snow")
        a.floor([(-0.9, -1.57), (0.9, -1.57), (0.9, -1.25), (-0.9, -1.25)], floor / 2 + 0.02, "snow")


HOMES = {"show": show, "couple": couple, "icicles": icicles_house, "dark": dark, "candles": candles, "kids": kids, "blue": blue, "engineer": engineer, "party": party, "grandmother": grandmother, "den": den, "dinner": dinner, "ladder": ladder}
