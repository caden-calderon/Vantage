"""The workshop, to the street, beside the garage. A minute ago he sat here: the lamp, the iron in its spring, coffee, the radio low. On the cradle the engine that is for her: it has been "nearly done" since he began to be home on Christmas Eves. It is to bring her parcel down
at four. Everything has its box and every box its label. Axes of the plan, floor at 0; along the left wall x runs away from the street."""

from __future__ import annotations

import math

import numpy as np
from encars import LONG, boxcar, caboose, engine, flatcar, wheel
from enline import BRASS, GREEN, IRON, STEEL, WOOD, rails
from enliving import clock
from enplan import X0, Y1
from enpost import afterwards, on_the_bench, packet_load
from endeeds import piece
from entown import box_of
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import framed
from small import cable, folded, ink, plugged, write
from tales import tool, tool_shape
from things import at, ball, dim, disc, glow, grained, level, light_bulb, quad
from walls import on

BLUE = srgb("#2a4a78", "paint")
"""The new engine's: the colour of her coat when they met."""
TOP = 0.90
"""The bench's top."""
MID = 2.25
"""Its middle (y)."""
STEAM: list[list[float]] = []


# --- The bench itself
def carcase(a: Asset) -> None:
    """Three planks off a loading platform, bolted; four by fours; a shelf of boxes; two drawers with cup pulls; a vise at the far end."""
    p = a.near
    half, deep = 1.30, 0.70
    wood = srgb("#5c4833", "wood_raw")
    for i, (y0, y1) in enumerate(((-deep, -0.465), (-0.462, -0.235), (-0.232, -0.002))):
        t = dim(wood, (1.12, 0.94, 1.02)[i])
        soft(p, (-half - 0.004 * (i % 2), y0, TOP - 0.055), (half + 0.006 * (i == 1), y1, TOP), 0.006, "wood_raw", t, "k" if i == 2 else "")
        for x in (-1.12, -0.38, 0.38, 1.12):  # bolts, sunk
            for y in ((y0 + 0.05), (y1 - 0.05)):
                disc(p, (x, y, TOP + 0.0006), 0.0095, "rubber", (0.4, 0.4, 0.4, 0), 12)
                disc(p, (x, y, TOP + 0.0012), 0.0062, "metal", IRON, 6)
    for x in (-1.20, 0.0, 1.20):
        for y in (-0.62, -0.08):
            p.box((x - 0.045, y - 0.045, 0), (x + 0.045, y + 0.045, TOP - 0.055), "wood_raw", dim(wood, 0.9), skip="bt")
    p.box((-1.24, -0.665, TOP - 0.145), (1.24, -0.635, TOP - 0.055), "wood_raw", dim(wood, 0.95), skip="t")
    p.box((-1.24, -0.64, 0.20), (1.24, -0.03, 0.222), "wood_raw", dim(wood, 0.85), skip="k")
    for i, x in enumerate((-0.98, -0.60, -0.22, 0.30, 0.68, 1.02)):
        with at(p, (x, -0.56, 0.222), 2 * math.sin(i * 5)):
            box_of(p, (0.34, 0.33, 0.30, 0.36, 0.33, 0.26)[i], 0.40, (0.24, 0.20, 0.27, 0.22, 0.25, 0.19)[i], i + 2)
    for x in (-0.62, 0.60):  # drawers under the top
        soft(p, (x - 0.24, -0.684, TOP - 0.20), (x + 0.24, -0.660, TOP - 0.062), 0.005, "paint", GREEN, "k")
        t = np.linspace(0, math.pi, 13)
        rim = np.c_[x + 0.045 * np.cos(t), np.full(13, -0.684), TOP - 0.128 - 0.020 * np.sin(t)]
        lip = np.c_[x + 0.041 * np.cos(t), -0.684 - 0.022 * np.sin(t), TOP - 0.128 - 0.013 * np.sin(t)]
        back = np.c_[x + 0.045 * np.cos(t), np.full(13, -0.684), np.full(13, TOP - 0.118)]
        for u, v, turn in ((back, lip, 1), (lip, rim, 1)):
            p.add(np.vstack([u, v]), [(i, i + 1, 14 + i, 13 + i)[::turn] for i in range(12)], "chrome", dim(BRASS, 0.8), smooth=True)
            p.add(np.vstack([u, v]), [(i, i + 1, 14 + i, 13 + i)[::-turn] for i in range(12)], "chrome", dim(BRASS, 0.5), smooth=True)
        quad(p, x - 0.035, TOP - 0.100, x + 0.035, TOP - 0.080, "paper", (0.93, 0.90, 0.80, 0), -0.6846)
        quad(p, x - 0.027, TOP - 0.093, x + 0.012, TOP - 0.088, "paper", ink("#26282e"), -0.6850)
    a.solid_box(-half, -deep, half, 0)
    vise(p, 1.10, -0.70)


def vise(p: Mesh, x: float, y: float) -> None:
    """Cast iron, grey-green where paint is left, its jaws bright; the bar of its screw slid to one side."""
    body = srgb("#46544c", "metal")
    with at(p, (x, y, TOP)):
        p.bevel_box((-0.07, 0.005, 0), (0.07, 0.17, 0.018), 0.005, "metal", body)
        soft(p, (-0.045, 0.02, 0.016), (0.045, 0.13, 0.085), 0.014, "metal", body, "b")
        p.bevel_box((-0.058, -0.004, 0.070), (0.058, 0.034, 0.112), 0.006, "metal", body)
        p.bevel_box((-0.058, -0.052, 0.045), (0.058, -0.016, 0.112), 0.008, "metal", body)
        for y0, y1 in ((-0.016, -0.011), (-0.009, -0.004)):
            p.box((-0.056, y0, 0.088), (0.056, y1, 0.1135), "chrome", (0.42, 0.42, 0.42, 0.05))
        p.tube([(0, -0.105, 0.062), (0, 0.03, 0.062)], 0.0125, "chrome", 14, STEEL)
        with at(p, (0, -0.105, 0.062), pitch=90):
            p.lathe([(0.0125, 0), (0.0175, 0.002), (0.0175, 0.022), (0.013, 0.026), (0.0004, 0.027)], "metal", 16, tint=STEEL)
        p.tube([(-0.035, -0.118, 0.078), (0.085, -0.118, 0.046)], 0.0052, "chrome", 10, STEEL)
        for e in ((-0.035, 0.078), (0.085, 0.046)):
            ball(p, (e[0], -0.118, e[1]), 0.0085, "chrome", STEEL, 12, 7)


# --- On the wall over it
def board_of_tools(p: Mesh) -> None:
    """Pegboard, brown; round every tool he has drawn a white line, once, slowly. One line is empty: that is the hammer in the garage, or it is not."""
    x0, x1, z0, z1 = -0.42, 1.28, 1.08, 1.92
    tan = srgb("#8a6440", "paint")
    p.box((x0, -0.012, z0), (x1, 0, z1), "paint", tan, skip="k")
    for a, b in ((z0 - 0.022, z0), (z1, z1 + 0.022)):
        p.box((x0 - 0.02, -0.020, a), (x1 + 0.02, 0, b), "oak", WOOD, skip="k")
    for a, b in ((x0 - 0.02, x0), (x1, x1 + 0.02)):
        p.box((a, -0.020, z0), (b, 0, z1), "oak", WOOD, skip="k")
    step = 0.0762
    for i in range(int((x1 - x0 - 0.04) / step) + 1):
        for j in range(int((z1 - z0 - 0.04) / step) + 1):
            u, w = x0 + 0.03 + i * step, z0 + 0.035 + j * step
            p.poly([(u - 0.003, -0.0126, w), (u, -0.0126, w - 0.003), (u + 0.003, -0.0126, w), (u, -0.0126, w + 0.003)], "paint", dim(tan, 0.2))
    white: Tint = (0.50, 0.49, 0.43, 0)
    x = x0 + 0.05
    row = (("saw", 0.24), ("hammer", 0.30), ("pliers", 0.18), ("pliers", 0.16), ("driver", 0.24), ("driver", 0.20), ("driver", 0.16), ("square", 0.26), ("gap", 0.27)), (("wrench", 0.28), ("wrench", 0.24), ("wrench", 0.21), ("wrench", 0.18), ("hammer", 0.22), ("pliers", 0.20), ("driver", 0.18), ("driver", 0.14), ("driver", 0.12), ("driver", 0.11))
    k = 0
    for j, tools in enumerate(row):
        x = x0 + (0.05 if j == 0 else 0.12)
        for kind, tall in tools:
            k += 1
            z, wide = 1.865 - 0.40 * j, {"saw": 0.42, "hammer": 0.15, "square": 0.2, "gap": 0.13}.get(kind, 0.072)
            if x + wide > x1 - 0.03:
                break
            u = x + wide / 2
            shape = tool_shape(kind, x, z, wide, tall)
            for a, b in zip(shape, [*shape[1:], shape[0]], strict=True):
                way = np.array([b[1] - a[1], a[0] - b[0]]) / max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6) * 0.0018
                p.poly([(a[0] + way[0], -0.0136, a[1] + way[1]), (b[0] + way[0], -0.0136, b[1] + way[1]), (b[0] - way[0], -0.0136, b[1] - way[1]), (a[0] - way[0], -0.0136, a[1] - way[1])], "trim", white)
            if kind != "gap":
                p.tube([(u, -0.012, z - 0.03), (u, -0.058, z - 0.03), (u, -0.062, z - 0.016)], 0.0024, "chrome", 6)
                with at(p, (0, -0.030, 0)):
                    tool(p, kind, x, z, wide, tall, k)
            x += wide + 0.052


def drawers(p: Mesh) -> None:
    """Steel, thirty small ones, each with a card in its slot; one stands out a finger, one is gone and its hole has been labelled too."""
    x0, z0, w, h, d = -1.27, 1.16, 0.72, 0.60, 0.17
    steel = srgb("#4c5e56", "metal")
    soft(p, (x0, -d, z0), (x0 + w, 0, z0 + h), 0.005, "metal", steel, "k")
    cw, ch = (w - 0.03) / 6, (h - 0.03) / 5
    for j in range(5):
        for i in range(6):
            x, z = x0 + 0.015 + cw * i, z0 + 0.015 + ch * j
            out = 0.035 if (i, j) == (4, 2) else 0.004
            if (i, j) == (1, 3):
                quad(p, x + 0.003, z + 0.003, x + cw - 0.003, z + ch - 0.003, "rubber", (0.2, 0.2, 0.2, 0), -d - 0.0005)
            else:
                soft(p, (x + 0.003, -d - out - 0.006, z + 0.003), (x + cw - 0.003, -d - 0.0002, z + ch - 0.003), 0.0024, "metal", dim(steel, 1.25), "k")
            y = -d - out - 0.0066 if (i, j) != (1, 3) else -d - 0.001
            u = x + cw / 2
            quad(p, u - 0.034, z + ch * 0.56, u + 0.034, z + ch * 0.56 + 0.024, "paper", (0.95, 0.92, 0.82, 0), y)
            n = 0.016 + 0.005 * ((i * 5 + j * 3) % 4)
            quad(p, u - 0.028, z + ch * 0.56 + 0.010, u - 0.028 + 2 * n, z + ch * 0.56 + 0.0145, "paper", ink("#26282e"), y - 0.0004)
            if (i, j) != (1, 3):
                with at(p, (u, y, z + ch * 0.28), pitch=90):
                    p.lathe([(0.004, 0), (0.0075, 0.010), (0.0066, 0.016), (0.0004, 0.0175)], "chrome", 9, tint=BRASS)
    for i, (x, r, tall, c) in enumerate(((-1.17, 0.036, 0.095, "#8a2a22"), (-1.08, 0.036, 0.095, "#c8b078"), (-0.97, 0.042, 0.075, "#2f5a44"), (-0.85, 0.034, 0.11, "#5a6a78"), (-0.72, 0.030, 0.06, "#c06a28"))):  # tins of paint on it, drips down their sides
        p.lathe([(r, 0), (r, tall - 0.006), (r * 1.04, tall - 0.004), (r * 1.04, tall), (r * 0.9, tall), (r * 0.88, tall - 0.004), (0.0004, tall - 0.004)], "metal", 22, (x, -0.085, z0 + h), srgb("#8c8c86", "metal"))
        p.lathe([(r * 1.012, tall * 0.22), (r * 1.012, tall * 0.80)], "paper", 22, (x, -0.085, z0 + h), srgb(c, "paper"))
        _ = i


# --- What he was at
def lamp(a: Asset) -> None:
    """Two arms, four springs, a head like a bell: from a drawing office that was closed. Clamped to the plank, bent right down over the work."""
    p = a.near
    t = srgb("#2c5140", "enamel")
    with at(p, (0.40, -0.14, TOP), -56):
        p.bevel_box((-0.028, -0.036, 0), (0.028, 0.036, 0.016), 0.005, "metal", IRON)
        p.lathe([(0.017, 0.016), (0.017, 0.040), (0.012, 0.046)], "metal", 18, tint=IRON)
        knee, wrist = np.array((0, 0.13, 0.33)), np.array((0, -0.33, 0.50))
        base = np.array((0, 0, 0.046))
        for s in (-1, 1):
            o = np.array((s * 0.015, 0, 0))
            p.tube([base + o, knee + o], 0.0042, "chrome", 9, STEEL)
            p.tube([knee + o, wrist + o], 0.0042, "chrome", 9, STEEL)
        turns, per = 13, 8  # the spring between them, from the foot to half way up, a wire hook at each end
        q = np.linspace(0.10, 0.56, turns * per)
        d = (knee - base) / np.linalg.norm(knee - base)
        nrm = np.cross(d, (1.0, 0, 0))
        w = np.arange(turns * per) / per * 2 * math.pi
        p.tube(base + (knee - base) * q[:, None] + 0.0062 * (np.cos(w)[:, None] * np.array((1.0, 0, 0)) + np.sin(w)[:, None] * nrm), 0.0011, "chrome", 5, STEEL, caps=False)
        for u, v in ((0.02, 0.10), (0.56, 0.80)):
            p.tube([base + (knee - base) * u, base + (knee - base) * v], 0.0011, "chrome", 5, STEEL, caps=False)
        for c, r in ((knee, 0.018), (wrist, 0.014)):
            with at(p, tuple(c), 90, pitch=90):
                p.lathe([(0.0004, -0.024), (r, -0.023), (r, 0.023), (0.0004, 0.024)], "metal", 20, tint=IRON)
        with at(p, tuple(wrist + (0, -0.030, -0.018)), 0, pitch=-24):
            prof = [(0.080, -0.128), (0.0815, -0.124), (0.078, -0.105), (0.064, -0.070), (0.040, -0.040), (0.030, -0.022), (0.029, 0.018), (0.022, 0.028), (0.010, 0.032), (0.0004, 0.0325)]
            p.lathe(prof, "enamel", 32, tint=t)
            inner = [(0.079, -0.127), (0.075, -0.104), (0.061, -0.069), (0.036, -0.040)]
            hot = np.repeat([(1.0, 0.62, 0.28, 0.16), (1.0, 0.66, 0.33, 0.26), (1.0, 0.70, 0.38, 0.45), (1.0, 0.74, 0.44, 0.75)], 33, 0)
            p.lathe(inner[::-1], "lit", 32, tint=hot[::-1])  # type: ignore[arg-type]
            light_bulb(p, (0, 0, -0.085), 8.0, 0.028, sides=18)
            a.lamp("table", (0, 0, -0.13), 0.40, size=0.045, room="bench")
    with at(p, (1.10, 0, 1.02)):  # we stand in the frame of the bench already
        end = plugged(p, turn=-1, hue="#4a3626")
    m = np.linalg.inv(p.frames[-1])
    e = m[:3, :3] @ end + m[:3, 3]
    cable(p, [(0.415, -0.115, TOP + 0.012), (0.47, -0.05, TOP + 0.0045), (0.62, -0.035, TOP + 0.0045), (0.85, -0.045, TOP + 0.0045), (1.02, -0.04, TOP + 0.006), (1.09, -0.028, TOP + 0.045), tuple(e)], 0.0030, srgb("#4a3626", "plastic"), 6, 5)


def cradle(p: Mesh) -> None:
    """Two blocks with a V, felt in it, on a turned board; the engine on them, her boiler still bare, her motor open, three wires that go nowhere yet. Beside her what is finished: a cab in blue, on a cork."""
    with at(p, (0.02, -0.40, TOP), -6):
        p.lathe([(0.0004, 0.0), (0.112, 0.0), (0.118, 0.004), (0.118, 0.012), (0.114, 0.016), (0.0004, 0.016)], "oak", 40, tint=dim(WOOD, 0.9))
        for x in (-0.040, 0.040):
            o = [(-0.030, 0), (0.030, 0), (0.030, 0.030), (0.016, 0.030), (0.008, 0.018), (-0.008, 0.018), (-0.016, 0.030), (-0.030, 0.030)]
            q = np.array([(x + s * 0.011, u, 0.016 + v) for s in (-1, 1) for u, v in o])
            p.add(q, [tuple(range(8))[::-1], tuple(range(8, 16)), *((i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(8))], "oak", WOOD)
        with at(p, (0, 0, 0.0325)):
            engine(p, BLUE, done=0.5, lit=False)
    with at(p, (0.215, -0.47, TOP)):  # the cab, painted, drying
        p.lathe([(0.012, 0), (0.010, 0.022), (0.0004, 0.0225)], "wood_raw", 14, tint=srgb("#a88a60", "wood_raw"))
        with at(p, (0, 0, 0.0225), 28):
            w, z1 = 0.0208, 0.037
            for s in (-1, 1):
                y0, y1 = sorted((s * w, s * (w - 0.0011)))
                for q in ((-0.013, 0, 0.013, 0.019), (-0.013, 0.019, -0.0095, z1), (0.0095, 0.019, 0.013, z1), (-0.0095, 0.0315, 0.0095, z1)):
                    p.box((q[0], y0, q[1]), (q[2], y1, q[3]), "car", srgb("#2a4a78", "car"))
                with at(p, (0, s * (w + 0.0002), 0), 0 if s < 0 else 180):  # a line of gold, and the hour she gets up for a number
                    quad(p, -0.011, 0.0022, 0.011, 0.0029, "trim", (0.55, 0.45, 0.18, 0))
                    write(p, "4", 0.0002, 0.0062, 0.0078, (0.56, 0.46, 0.20, 0), -0.0002, 0.17, mat="trim", middle=True)
            for x in (-0.013, 0.0119):
                p.box((x, -w + 0.0011, 0), (x + 0.0011, w - 0.0011, 0.019 if x < 0 else z1), "car", srgb("#2a4a78", "car"))
            u = np.linspace(-1, 1, 15)
            arch = np.c_[u * (w + 0.002), z1 - 0.0005 + 0.0062 * (1 - np.abs(u) ** 2.2)]
            v = np.vstack([np.c_[np.full(15, x), arch] for x in (-0.0155, 0.0150)])
            p.add(v, [(15 + i, 16 + i, i + 1, i) for i in range(14)], "car", srgb("#1a2c48", "car"), smooth=True)
            p.add(v - (0, 0, 0.0009), [(i, i + 1, 16 + i, 15 + i) for i in range(14)], "car", srgb("#14202f", "car"), smooth=True)


def tools_out(a: Asset) -> None:
    """The iron in its spring, still hot; solder; a muffin tin of wheels and what holds them on; a brush in a jar; tweezers on a square of felt; his other spectacles; the drawing, held flat by an insulator and a rail end; coffee."""
    p = a.near
    with at(p, (0.42, -0.42, TOP), 28):
        p.bevel_box((-0.055, -0.032, 0), (0.055, 0.032, 0.010), 0.003, "metal", IRON)
        q = np.linspace(0, 1, 111)
        w = q * 2 * math.pi * 11
        r = 0.0135 + 0.006 * q
        c = np.c_[-0.020 + 0.070 * q, 0 * q, 0.030 + 0.050 * q]
        side_, up = np.array((0, 1.0, 0)), np.array((-0.58, 0, 0.81))
        p.tube(c + (r * np.cos(w))[:, None] * side_ + (r * np.sin(w))[:, None] * up, 0.0013, "chrome", 5, STEEL, caps=False)
        p.tube([(-0.024, 0, 0.010), (-0.026, 0, 0.022), (-0.020, 0.0135, 0.030)], 0.0016, "chrome", 6, STEEL, caps=False)
        d = np.array((0.81, 0, 0.58))
        s = np.array((-0.022, 0, 0.0285))
        p.tube([s, s + d * 0.010, s + d * 0.032], [0.0010, 0.0032, 0.0034], "chrome", 10, (0.40, 0.36, 0.32, 0.1))
        p.tube([s + d * 0.032, s + d * 0.105], 0.0062, "chrome", 12, (0.36, 0.33, 0.30, 0.1))
        p.tube([s + d * 0.105, s + d * 0.112, s + d * 0.120, s + d * 0.165, s + d * 0.205, s + d * 0.212], [0.0125, 0.0135, 0.0105, 0.0115, 0.0098, 0.0060], "oak", 16, srgb("#8a4a2a", "oak"))
        ball(p, tuple(s + d * 0.003), 0.0016, "lit", glow("#ff7a28", 1.2), 8, 4)
        e = s + d * 0.212
        cable(p, [tuple(e), tuple(e + d * 0.03 + (0, 0.004, 0)), (0.205, 0.045, 0.060), (0.225, 0.10, 0.008), (0.17, 0.17, 0.0045), (0.10, 0.27, 0.0045)], 0.0032, srgb("#1c1c1e", "plastic"), 6, 5)
        p.bevel_box((-0.050, -0.026, 0.010), (-0.030, 0.026, 0.017), 0.003, "carpet", srgb("#b8923c", "carpet"))
    with at(p, (0.55, -0.27, TOP)):  # solder on its reel, an end of it up in the air
        for z in (0.0, 0.045):
            p.lathe([(0.0004, z), (0.031, z), (0.031, z + 0.003), (0.0004, z + 0.003)], "plastic", 26, tint=srgb("#7a2a22", "plastic"))
        for i in range(12):
            z = 0.0045 + 0.0034 * i
            p.lathe([(0.0225, z), (0.0245, z + 0.0017), (0.0225, z + 0.0034)], "chrome", 24, tint=(0.44, 0.44, 0.44, 0.05))
        cable(p, [(0.0245, 0.0, 0.040), (0.024, -0.020, 0.043), (0.010, -0.040, 0.052), (-0.022, -0.055, 0.066), (-0.050, -0.052, 0.060)], 0.0010, (0.46, 0.46, 0.46, 0), 6, 5, "chrome")
    with at(p, (-0.36, -0.46, TOP), 7):  # the muffin tin
        tin = srgb("#5a5a58", "metal")
        o = lambda g, z: raise_(oblong(-0.135 + g, -0.095 + g, 0.135 - g, 0.095 - g, 0.02, 4), z)
        cups = [(-0.085 + 0.085 * i, -0.045 + 0.09 * j) for j in range(2) for i in range(3)]
        n = 20
        t = np.arange(n) / n * 2 * math.pi + math.pi / 20
        for cx, cy in cups:  # the plate between them, in six pieces, each a square with a round hole
            x0, x1, y0, y1 = cx - 0.0425 - (0.0075 if cx < 0 else 0), cx + 0.0425 + (0.0075 if cx > 0 else 0), (-0.095 if cy < 0 else 0.0), (0.0 if cy < 0 else 0.095)
            k = np.minimum(np.where(np.cos(t) > 0, x1 - cx, cx - x0) / np.maximum(np.abs(np.cos(t)), 1e-9), np.where(np.sin(t) > 0, y1 - cy, cy - y0) / np.maximum(np.abs(np.sin(t)), 1e-9))
            outer = np.c_[cx + k * np.cos(t), cy + k * np.sin(t), np.full(n, 0.030)]
            corner = [(x1, y1), (x0, y1), (x0, y0), (x1, y0)]
            for c in corner:
                j = int(np.argmin(np.hypot(outer[:, 0] - c[0], outer[:, 1] - c[1])))
                outer[j, :2] = c
            ring = lambda r, z, cx=cx, cy=cy: np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.full(n, z)]
            loops(p, [outer, ring(0.0365, 0.030), ring(0.0345, 0.0285), ring(0.0275, 0.003), ring(0.0255, 0.0015)], "metal", [tin, tin, dim(tin, 0.9), dim(tin, 0.6), dim(tin, 0.6)], cap=True)
            loops(p, [ring(0.0258, 0.0), ring(0.0282, 0.0025), ring(0.0355, 0.0285)], "metal", dim(tin, 0.7))
        loops(p, [o(0.0, 0.030), o(-0.003, 0.0285), o(-0.0015, 0.0265)][::-1], "metal", tin)
        rng = np.random.default_rng(5)
        for i in range(5):  # wheels
            with at(p, (cups[0][0] + 0.012 * math.cos(i * 1.9), cups[0][1] + 0.011 * math.sin(i * 1.9), 0.0045 + 0.0024 * i), 40 * i, pitch=6 * (i % 3 - 1)), at(p, pitch=-90), at(p, (0, 0, -0.0112)):
                wheel(p, 0, -1, 0.0112, srgb("#8a1c18", "paint"), 0)
        for k, (many, r, c, mat) in enumerate(((7, 0.0034, (0.5, 0.42, 0.25, 0), "chrome"), (8, 0.0030, (0.42, 0.42, 0.43, 0), "chrome"), (6, 0.0042, srgb("#5a4030", "metal"), "metal"), (7, 0.0030, (0.52, 0.45, 0.28, 0), "chrome"), (6, 0.0050, (0.4, 0.4, 0.42, 0), "metal"))):
            cx, cy = cups[k + 1]
            for i in range(many):
                u, v = rng.normal(0, 0.0105, 2)
                with at(p, (cx + float(np.clip(u, -0.02, 0.02)), cy + float(np.clip(v, -0.02, 0.02)), 0.0035 + 0.0042 * float(rng.random())), float(rng.uniform(0, 360)), pitch=float(rng.uniform(-70, 70))):
                    p.lathe([(0.0003, -r * 2.3), (r * 0.45, -r * 2.0), (r * 0.45, -0.0006), (r, -0.0004), (r, 0.0010), (0.0004, 0.0012)], mat, 6, tint=c)
    with at(p, (0.20, -0.62, TOP + 0.0006), -4):  # felt, tweezers, a small file, two rods that belong to her
        level(p, -0.10, -0.045, 0.10, 0.055, 0.0012, "carpet", srgb("#3a5a48", "carpet"))
        for s in (-1, 1):
            p.tube([(-0.075, -0.018, 0.0040), (-0.030, -0.018 + s * 0.0055, 0.0040), (0.030, -0.016 + s * 0.0010, 0.0036)], [0.0022, 0.0027, 0.0007], "chrome", 7)
        p.tube([(-0.06, 0.030, 0.0085), (0.02, 0.030, 0.0085), (0.03, 0.030, 0.0045), (0.085, 0.030, 0.0035)], [0.0072, 0.0068, 0.0022, 0.0016], "oak", 10, srgb("#a8783c", "oak"))
        for k in range(2):
            v = [(0.045 + 0.0 * k, 0.000 + 0.009 * k), (0.090, 0.004 + 0.009 * k)]
            p.box((v[0][0], v[0][1], 0.0012), (v[1][0], v[0][1] + 0.0026, 0.0022), "chrome", PLAIN, skip="b")
    with at(p, (-0.76, -0.33, TOP), 9):  # the drawing, rolled out, its far edge still curling
        w, h = 0.46, 0.32
        blue, line_ = srgb("#2a4c84", "paper"), (0.80, 0.86, 0.95, 0)
        p.grid(lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * h, 0.0016 + 0.045 * np.clip((u - 0.86) / 0.14, 0, 1) ** 1.8 + 0.010 * np.clip((0.06 - u) / 0.06, 0, 1) ** 2], 18, 2, "paper", blue)
        for q in ((-0.18, -0.02, 0.11, -0.0185), (-0.18, 0.055, 0.11, 0.0565), (-0.18, -0.02, -0.1785, 0.0565), (0.1085, -0.02, 0.11, 0.0565), (-0.15, 0.0565, -0.1485, 0.095), (-0.125, 0.0565, -0.1235, 0.095), (-0.15, 0.0935, -0.1235, 0.095), (0.05, 0.0565, 0.0515, 0.105), (0.05, 0.1035, 0.112, 0.105), (-0.20, -0.09, 0.12, -0.0888), (0.02, -0.135, 0.13, -0.134), (0.02, -0.110, 0.13, -0.109)):
            level(p, *q, 0.0024, "paper", line_)
        t = np.linspace(0, 2 * math.pi, 25)
        for cx in (-0.115, -0.045, 0.025):
            for r in (0.030, 0.006):
                a_, b_ = (np.c_[cx + k * np.cos(t), -0.034 + k * np.sin(t), np.full(25, 0.0026)] for k in (r, r - 0.0014))
                p.add(np.vstack([a_, b_]), [(i, i + 1, 26 + i, 25 + i) for i in range(24)], "paper", line_)
        with at(p, (-0.205, 0.125, 0.0024)):
            from enline import insulator
            insulator(p, 0.9)
        with at(p, (0.165, -0.135, 0.0024), 20):  # a slice of the last rail
            rail_end(p)
    with at(p, (-0.13, -0.18, TOP)):  # coffee, not yet cold
        g = srgb("#2f5a44", "glaze")
        p.lathe([(0.034, 0), (0.038, 0.003), (0.0405, 0.012), (0.0405, 0.088), (0.0395, 0.091), (0.0368, 0.0895), (0.0360, 0.05)], "glaze", 26, tint=srgb("#d2ccba", "glaze"))
        p.lathe([(0.0408, 0.074), (0.0408, 0.080)], "glaze", 26, tint=g)
        p.lathe([(0.0365, 0.068), (0.0004, 0.068)], "glaze", 24, tint=srgb("#241006", "glaze"))
        q = np.linspace(-1.4, 1.4, 11)
        p.tube(np.c_[0.038 + 0.028 * np.cos(q) ** 0.7, 0 * q, 0.046 + 0.027 * np.sin(q)], 0.0052, "glaze", 9, srgb("#d2ccba", "glaze"), caps=False)
        STEAM.append([round(float(v), 3) for v in p.world((0, 0, 0.09))])
    with at(p, (-0.055, -0.615, TOP), 74):  # spectacles for near things, one arm mended with the solder
        for s in (-1, 1):
            t = np.linspace(0, 2 * math.pi, 21)
            p.tube(np.c_[s * 0.030 + 0.023 * np.cos(t), 0.004 * np.cos(t * 1), 0.0195 + 0.0175 * np.sin(t)], 0.0015, "plastic", 7, srgb("#3a2416", "plastic"), caps=False)
            p.tube(bend([(s * 0.053, 0.002, 0.026), (s * 0.055, 0.05, 0.021), (s * 0.052, 0.10, 0.0125), (s * 0.050, 0.128, 0.003)], 3), 0.0017, "plastic", 7, srgb("#3a2416", "plastic"))
        p.tube([(-0.007, 0, 0.026), (0, -0.001, 0.0285), (0.007, 0, 0.026)], 0.0015, "plastic", 7, srgb("#3a2416", "plastic"), caps=False)
        ball(p, (0.053, 0.003, 0.026), 0.0032, "chrome", (0.42, 0.42, 0.42, 0), 10, 6)


def rail_end(p: Mesh) -> None:
    """A finger's length of rail, sawn off, polished on the cut, rust on its web: head, web, foot."""
    o = [(-0.030, 0), (0.030, 0), (0.030, 0.005), (0.006, 0.011), (0.0045, 0.018), (0.0045, 0.040), (0.007, 0.045), (0.0165, 0.047), (0.0175, 0.050), (0.0175, 0.058), (0.0150, 0.062), (-0.0150, 0.062), (-0.0175, 0.058), (-0.0175, 0.050), (-0.0165, 0.047), (-0.007, 0.045), (-0.0045, 0.040), (-0.0045, 0.018), (-0.006, 0.011), (-0.030, 0.005)]
    n = len(o)
    rust = srgb("#5a3222", "metal")
    v = np.array([(x, y, z) for y in (-0.028, 0.028) for x, z in o])
    p.add(v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "metal", rust)
    p.add(v, [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))], "chrome", (0.46, 0.45, 0.43, 0))
    p.poly([(-0.0150, -0.028, 0.0622), (0.0150, -0.028, 0.0622), (0.0150, 0.028, 0.0622), (-0.0150, 0.028, 0.0622)], "chrome", (0.5, 0.5, 0.5, 0))


def radio(a: Asset) -> None:
    """In a case of walnut veneer, one corner lifted; cloth with a brass bar across it; a dial like a slice of melon. Turned low, a choir under the hiss."""
    p = a.near
    with at(p, (0.88, -0.20, TOP), -14):
        w, h, d = 0.19, 0.225, 0.095
        wood: Tint = (0.70, 0.56, 0.46, 0.05)
        ring = lambda g, y: np.array([(x, y, z) for x, z in oblong(-w + g, 0.008 + g, w - g, h - g, (0.012, 0.05 - g * 0.5, 0.05 - g * 0.5, 0.012), 6)])
        loops(p, [ring(0.004, d), ring(0.0, d - 0.006), ring(0.0, -d + 0.008), ring(0.003, -d + 0.002), ring(0.010, -d), ring(0.016, -d + 0.004)], "walnut", wood, first=True)
        inner = ring(0.016, -d + 0.004)
        p.poly(inner, "walnut", dim(wood, 0.9))
        for x in (-0.14, 0.14):
            p.box((x - 0.014, -0.07, 0), (x + 0.014, 0.07, 0.009), "rubber", skip="bt")
        x0, x1, z0, z1, y = -0.165, 0.045, 0.045, 0.195, -d + 0.0032
        quad(p, x0, z0, x1, z1, "cloth_plain", srgb("#8f7a50", "cloth_plain"), y)
        for i in range(5):
            u = x0 + (x1 - x0) * (i + 0.5) / 5
            p.box((u - 0.004, y - 0.006, z0), (u + 0.004, y, z1), "walnut", dim(wood, 1.1), skip="kbt")
        p.box((x0 - 0.004, y - 0.0075, 0.116), (x1 + 0.004, y - 0.004, 0.124), "chrome", BRASS)
        n = 20
        t = np.linspace(math.radians(200), math.radians(-20), n)
        c = np.array((0.112, 0.128))
        r0, r1 = 0.026, 0.056
        v = np.array([(c[0] + r * math.cos(q), y - 0.0008, c[1] + r * math.sin(q)) for r in (r0, r1) for q in t])
        e = np.r_[0.10 + 0.13 * np.exp(-((np.linspace(-1, 1, n) / 0.5) ** 2)), 0.05 + 0.07 * np.exp(-((np.linspace(-1, 1, n) / 0.5) ** 2))]
        p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "lit", np.c_[np.tile((1.0, 0.60, 0.22), (2 * n, 1)), e], smooth=True)
        for q in np.linspace(math.radians(190), math.radians(-10), 11):
            s, k = math.sin(q), math.cos(q)
            p.poly([(c[0] + r * k - f * s * 0.0007, y - 0.0014, c[1] + r * s + f * k * 0.0007) for r, f in ((0.040, 1), (0.040, -1), (0.050, -1), (0.050, 1))], "paint", (0.04, 0.02, 0.01, 0))
        q = math.radians(118)
        p.tube([(c[0] + 0.024 * math.cos(q), y - 0.003, c[1] + 0.024 * math.sin(q)), (c[0] + 0.054 * math.cos(q), y - 0.003, c[1] + 0.054 * math.sin(q))], 0.0009, "paint", 5, srgb("#a81c14"))
        p.tube([(c[0] + 0.0575 * math.cos(u), y - 0.001, c[1] + 0.0575 * math.sin(u)) for u in t], 0.0022, "chrome", 7, BRASS, caps=False)
        for x, z, r in ((0.112, 0.128, 0.020), (0.080, 0.052, 0.0145), (0.142, 0.052, 0.0145)):
            with at(p, (x, y, z), pitch=90):
                p.lathe([(r, 0), (r, 0.010), (r * 0.86, 0.016), (0.0004, 0.017)], "plastic", 24, tint=srgb("#2a1c14", "plastic"))
                p.lathe([(r * 0.62, 0.0166), (r * 0.60, 0.0172), (0.0004, 0.0173)], "chrome", 20, tint=BRASS)
        a.sound("music", (0, 0, 0.12))
        a.lamp("figure", (0.10, -0.16, 0.13), 0.012, (1.0, 0.55, 0.2), 0.03, room="bench")


def for_her(a: Asset) -> None:
    """At the near end a yard of track screwed to a plank; on it the flat car, loaded: the packet for her (enpost.py). The blue engine was to take it down at four and is not finished, so it goes when one leaves the room."""
    p = a.near
    with at(p, (-0.60, -0.632, TOP), 1.5):
        p.bevel_box((-0.27, -0.034, 0), (0.27, 0.034, 0.012), 0.003, "oak", WOOD)
        rails(p, np.array([(-0.26, 0, 0.018), (0.26, 0, 0.018)]), 0.0185, 31)
        with at(p, (0.08, 0, 0.018)):
            flatcar(p)
            with piece(a, "packet", "goes", "packet sent"), at(p, (0, 0, 0.0174)):
                packet_load(p)


def stool(a: Asset) -> None:
    """High, three legs of oak, a round cushion of the coach's plush; pushed back, a cardigan slipped down on its rung side."""
    p = a.near
    with at(p, (-2.56, 2.22, 0), 20):
        wood: Tint = (0.34, 0.31, 0.29, 0.07)
        for i in range(3):
            t = i * 2 * math.pi / 3 + 0.4
            c, s = math.cos(t), math.sin(t)
            p.tube([(0.200 * c, 0.200 * s, 0), (0.198 * c, 0.198 * s, 0.01), (0.112 * c, 0.112 * s, 0.60)], [0.0145, 0.0165, 0.0185], "oak", 12, wood)
        t = np.linspace(0, 2 * math.pi, 31)
        p.tube(np.c_[0.171 * np.cos(t), 0.171 * np.sin(t), np.full(31, 0.20)], 0.0085, "chrome", 9, STEEL, caps=False)
        p.lathe([(0.0004, 0.595), (0.150, 0.595), (0.158, 0.600), (0.158, 0.618), (0.150, 0.624)], "oak", 32, tint=wood)
        p.lathe([(0.152, 0.622), (0.160, 0.634), (0.155, 0.652), (0.125, 0.664), (0.06, 0.662), (0.0004, 0.659)], "cloth_plain", 32, tint=srgb("#4a5e3c", "cloth_plain"))
        a.solid_circle((0, 0), 0.17, 0.68)


# --- The rest of the room
def shelves(a: Asset) -> None:
    """Along the hall's wall to the back: four boards from floor to shoulder, uprights of angle iron; the boxes the trains came in, or that he has made for them, all one way round. In front of them, on a bit of track each, what is too good for a box."""
    p = a.near
    with on(p, "E", -1.15, 4.62):  # x runs toward the street
        half, deep = 1.28, 0.34
        for x in (-half, -0.02, half - 0.03):
            for y in (-deep, -0.034):
                for q in (((x, y, 0), (x + 0.034, y + 0.003, 1.86)), ((x, y, 0), (x + 0.003, y + 0.034, 1.86))):
                    p.box(*q, "paint", GREEN, skip="b")
        k = 0
        for j, z in enumerate((0.14, 0.62, 1.10, 1.56)):
            p.box((-half, -deep + 0.002, z - 0.02), (half + 0.004, -0.004, z), "oak", dim(WOOD, 0.95), skip="k")
            quad(p, -half + 0.2, z - 0.0175, -half + 0.32, z - 0.0025, "paper", (0.93, 0.90, 0.80, 0), -deep + 0.0012)
            x = -half + 0.04
            while x < half - 0.18:
                k += 1
                w = (0.19, 0.23, 0.17, 0.27, 0.21)[(k * 3 + j) % 5]
                h = (0.24, 0.17, 0.30, 0.20)[(k + j) % 4] * (1.0 if j < 2 else 0.8)
                if j == 2 and 6 < k % 9 + 6 < 10 or (j == 3 and x > 0.2):
                    x += 0.10
                    continue
                if x + w > half:
                    break
                with at(p, (x + w / 2, -deep + (0.10 if j == 2 else 0.03), z)):
                    box_of(p, w - 0.012, deep - (0.13 if j == 2 else 0.06), h, k)
                x += w
        for x, z, car in ((0.62, 1.56, boxcar), (0.84, 1.56, caboose), (0.99, 1.56, None)):
            if car is None:
                continue
            with at(p, (x, -deep + 0.075, z), 0):
                p.box((-0.10, -0.022, 0), (0.10, 0.022, 0.008), "oak", (0.30, 0.27, 0.26, 0.05), skip="b")
                rails(p, np.array([(-0.095, 0, 0.0140), (0.095, 0, 0.0140)]), 0.02, 5)
                with at(p, (0, 0, 0.0140)):
                    car(p)
        a.solid_box(-half, -deep, half, 0)


def tower(a: Asset) -> None:
    """On a table by the garage door the tower he kept, a man's forearm high, under a sheet that has been half drawn off it: stairs, a stove pipe, seven windows glazed, five not. The levers in it can be thrown. He began it the week it was pulled down."""
    p = a.near
    x, y = -2.62, 5.66
    with at(p, (x, y, 0)):
        wood: Tint = (0.40, 0.37, 0.35, 0.05)
        p.bevel_box((-0.42, -0.28, 0.715), (0.42, 0.28, 0.74), 0.005, "oak", wood)
        for s in (-1, 1):
            for t in (-1, 1):
                p.box((s * 0.37 - 0.022, t * 0.23 - 0.022, 0), (s * 0.37 + 0.022, t * 0.23 + 0.022, 0.715), "oak", wood, skip="bt")
        p.box((-0.37, -0.245, 0.62), (0.37, -0.225, 0.715), "oak", wood, skip="bt")
        a.solid_box(-0.42, -0.28, 0.42, 0.28, 0.9)
        with at(p, (0.02, 0.0, 0.74), 24):
            k = 0.052  # one to nineteen: nobody else's scale
            with at(p, scale=k):
                grey, white, green = srgb("#8a8d80", "siding"), srgb("#d8d2c0", "trim"), srgb("#3a4c3e", "paint")
                first = len(p.faces)
                p.box((-2.0, -1.6, 0.0), (2.0, 1.6, 0.35), "brick_old", PLAIN, skip="b")
                p.box((-1.9, -1.5, 0.35), (1.9, 1.5, 3.0), "siding", grey, skip="bt")
                p.box((-2.0, -1.6, 3.0), (2.0, 1.6, 3.18), "trim", white)
                for i in range(first, len(p.faces)):
                    if p.mats[i] in ("siding", "brick_old"):
                        p.uvs[i] = p.uvs[i] / k
                # Upstairs: posts, a band under the windows and one over them, sashes; through what is not glazed yet one sees levers
                for q in ((-1.95, -1.55, -1.75, -1.35), (1.75, -1.55, 1.95, -1.35), (-1.95, 1.35, -1.75, 1.55), (1.75, 1.35, 1.95, 1.55)):
                    p.box((q[0], q[1], 3.18), (q[2], q[3], 5.1), "trim", white, skip="bt")
                for yaw, w in ((0, 1.95), (90, 1.55), (180, 1.95), (-90, 1.55)):
                    d = 1.55 if yaw in (0, 180) else 1.95
                    with at(p, (0, 0, 0), yaw):
                        for z0, z1 in ((3.18, 3.85), (4.92, 5.1)):
                            p.box((-w, -d, z0), (w, -d + 0.08, z1), "trim", white if z0 > 4 else grey, skip="lr")
                        n = 4 if w > 1.8 else 3
                        for i in range(n):
                            u0, u1 = -w + 0.2 + (2 * w - 0.4) * i / n, -w + 0.2 + (2 * w - 0.4) * (i + 1) / n
                            for q in ((u0, 3.85, u0 + 0.06, 4.92), (u1 - 0.06, 3.85, u1, 4.92), (u0, 3.85, u1, 3.92), (u0, 4.85, u1, 4.92), (u0, 4.36, u1, 4.41)):
                                p.box((q[0], -d + 0.01, q[1]), (q[2], -d + 0.06, q[3]), "trim", white)
                p.box((-1.86, -1.46, 3.19), (1.86, 1.46, 3.22), "wood_raw", srgb("#7a624a", "wood_raw"), skip="b")
                p.box((-1.2, 0.35, 3.22), (1.2, 0.75, 3.5), "paint", green, skip="b")
                for i in range(9):
                    u = -1.0 + 0.25 * i
                    p.tube([(u, 0.55, 3.5), (u, 0.50 - 0.18 * (i % 3 == 0), 4.45)], 0.035, "chrome", 7, STEEL)
                    p.tube([(u, 0.50 - 0.16 * (i % 3 == 0), 4.35), (u, 0.50 - 0.20 * (i % 3 == 0), 4.55)], 0.05, "paint", 8, srgb(("#a82a20", "#c8c4b8", "#2a4a8a")[i % 3]))
                # A hipped roof, slated on two sides, bare battens on the others
                e, r0, r1, zt = 0.65, 5.1, 6.4, 0.6
                c = [(-1.95 - e, -1.55 - e, r0), (1.95 + e, -1.55 - e, r0), (1.95 + e, 1.55 + e, r0), (-1.95 - e, 1.55 + e, r0), (-zt, 0, r1), (zt, 0, r1)]
                first = len(p.faces)
                p.add(np.array(c), [(0, 1, 5, 4), (3, 0, 4)], "shingle", (0.42, 0.42, 0.44, 0))
                for i in range(first, len(p.faces)):
                    p.uvs[i] = p.uvs[i] / k
                p.add(np.array(c), [(1, 2, 5), (2, 3, 4, 5)], "wood_raw", srgb("#a88a64", "wood_raw"))
                p.add(np.array(c), [(3, 2, 1, 0)], "trim", dim(white, 0.7))
                for i in range(7):
                    f = (i + 0.5) / 7
                    q0, q1 = np.array(c[2]) * (1 - f) + np.array(c[5]) * f, np.array(c[3]) * (1 - f) + np.array(c[4]) * f
                    p.tube([q0 + (0, 0.02, 0.03), q1 + (0, 0.02, 0.03)], 0.03, "wood_raw", 4, srgb("#8a6a48", "wood_raw"))
                p.tube([(1.0, 0.6, 5.6), (1.0, 0.6, 7.2)], 0.11, "metal", 12, IRON)
                p.lathe([(0.11, 7.15), (0.24, 7.2), (0.0004, 7.45)], "metal", 14, (1.0, 0.6, 0), IRON)
                # The outside stair, its rail, a door at its top that stands open
                for i in range(12):
                    p.box((-2.95, -1.45 + 0.24 * i, 0.26 * i), (-1.98, -1.17 + 0.24 * i, 0.26 * i + 0.06), "wood_raw", srgb("#8a7050", "wood_raw"))
                for u in (-2.95, -2.02):
                    p.tube([(u, -1.4, 0.0), (u, 1.5, 3.1)], 0.045, "wood_raw", 5, srgb("#7a6248", "wood_raw"))
                p.tube([(-2.95, -1.4, 0.95), (-2.95, 1.5, 4.05)], 0.04, "trim", 6, white)
                for i in range(5):
                    p.tube([(-2.95, -1.4 + 0.72 * i, 0.77 * i), (-2.95, -1.4 + 0.72 * i, 0.95 + 0.77 * i)], 0.035, "trim", 5, white)
                p.box((-3.0, 1.2, 3.05), (-1.95, 2.4, 3.15), "wood_raw", srgb("#8a7050", "wood_raw"))
        with at(p, (-0.27, -0.12, 0.741), 12):  # glass for the five: slips the size of a stamp in a saucer
            p.lathe([(0.034, 0), (0.050, 0.009), (0.053, 0.014), (0.050, 0.0135), (0.034, 0.005), (0.0004, 0.004)], "glaze", 26, tint=(0.58, 0.57, 0.53, 0))
            for i in range(5):
                with at(p, (0.004 * math.cos(i * 2), 0.005 * math.sin(i * 2), 0.0062 + 0.0009 * i), 25 * i):
                    p.poly([(-0.014, -0.019, 0), (0.014, -0.019, 0), (0.014, 0.019, 0), (-0.014, 0.019, 0)], "chrome", (0.30, 0.34, 0.34, 0))
        with at(p, (0.26, 0.10, 0.741), -8):
            folded(p, 0.22, 0.26, 0.035, srgb("#b8b2a0", "cloth_plain"), "cloth_plain", 4)
    with on(p, "N", -2.62, 6.05, 1.58):
        framed(p, "snaps", "box_train", 0.50, None, "oak", (0.34, 0.31, 0.30, 0), 0.02, 0.0)


def lumber(a: Asset) -> None:
    """In the corner behind the bench: laths, a length of moulding, two rolls of painted paper sky; all with their lengths pencilled on the end."""
    p = a.near
    rng = np.random.default_rng(3)
    for i in range(8):
        x, y = -3.62 + 0.045 * (i % 4), 3.78 + 0.05 * (i // 4) + 0.012 * (i % 3)
        long = float(rng.uniform(1.35, 2.0))
        with at(p, (x, y, 0), 0, roll=-3.0 - 0.6 * (i % 3), pitch=0):
            p.box((-0.010, -0.018, 0.0), (0.010, 0.018, long), "wood_raw", dim(srgb("#b89868", "wood_raw"), float(rng.uniform(0.8, 1.15))), skip="b")
    for i, (x, y, r, c) in enumerate(((-3.60, 4.02, 0.032, "#e0d8c0"), (-3.52, 4.06, 0.028, "#4a6a94"))):
        with at(p, (x, y, 0), 0, roll=-4 - i):
            p.lathe([(0.0004, 0.002), (r, 0.0), (r, 1.15 - 0.2 * i), (r * 0.9, 1.152 - 0.2 * i), (r * 0.55, 1.13 - 0.2 * i), (0.0004, 1.12 - 0.2 * i)], "paper", 20, tint=srgb(c, "paper"))
    a.solid_box(X0, 3.70, -3.44, 4.12)


def bench(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    with on(p, "W", X0, MID):
        carcase(a)
        board_of_tools(p)
        drawers(p)
        lamp(a)
        cradle(p)
        tools_out(a)
        radio(a)
        for_her(a)
        with at(p, (0, 0, TOP)):
            on_the_bench(a)
    afterwards()
    stool(a)
    shelves(a)
    tower(a)
    lumber(a)
    with on(p, "E", -1.15, 0.90, 1.80):
        clock(p, 0.128, 11, 58, "#26262a")
        p.bevel_box((-0.062, -0.004, -0.2295), (0.062, 0, -0.2005), 0.002, "chrome", BRASS)
        quad(p, -0.038, -0.2195, 0.038, -0.2105, "plastic", srgb("#17171a", "plastic"), -0.0044)
    grained(p, first)


__all__ = ["LONG", "Y1", "bench"]
