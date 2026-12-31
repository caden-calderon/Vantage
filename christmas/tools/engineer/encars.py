"""What runs on the line: an engine with her tender, a box car, a gondola, a flat car, a caboose, one to sixty-four. Every one stands on z 0 = the rails' top, its middle at the origin, its nose toward +x.
`trains` puts those that are out tonight on the line; entrain.py makes each an asset of its own, for a page that lets them go."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from enline import BRASS, GAUGE, IRON, place, rivets
from kit import Asset, Mesh, Tint, srgb
from small import write
from things import at, ball, dim, glow, quad

BLACK, RED = srgb("#17171a", "metal"), srgb("#8e2420", "paint")
LINER = srgb("#24452f", "paint")
"""The engine's green: that of the table's boards and the hall's."""
HOOK = 0.0075
"""How far a coupling stands out."""


def along(p: Mesh, x: float, z: float, prof: Sequence[tuple[float, float]], mat: str, tint: Tint, sides: int = 20, y: float = 0.0) -> None:
    """Turned about the way the thing runs: (radius, how far toward the nose from x)."""
    with at(p, (x, y, z), 90, pitch=90):  # its axis lies along x
        p.lathe(list(prof), mat, sides, tint=tint)


def wheel(p: Mesh, x: float, side: int, r: float, tint: Tint = BLACK, spokes: int = 0) -> None:
    """On the rail, its face outward: tread, flange, and spokes over the dark."""
    y = side * GAUGE / 2
    with at(p, (x, y, r), 0 if side < 0 else 180, pitch=90):
        p.lathe([(r + 0.0014, -0.0016), (r + 0.0014, -0.0009), (r, -0.0005), (r, 0.0018), (r * 0.82, 0.0020), (r * 0.80, 0.0012)] if spokes else [(r + 0.0013, -0.0012), (r, 0.0018), (r * 0.80, 0.0014)], "chrome", 20 if spokes else 10, tint=(0.24, 0.235, 0.23, 0.12))
        n = 20 if spokes else 10
        t = np.arange(n) / n * 2 * math.pi
        p.poly([(r * 0.81 * math.cos(q), r * 0.81 * math.sin(q), 0.0011 if not spokes else 0.0003) for q in t], "metal", dim(tint, 0.55 if spokes else 1.0))
        for i in range(spokes):
            q = i * 2 * math.pi / spokes
            c, s, w = math.cos(q), math.sin(q), r * 0.05
            p.poly([(r * 0.1 * c + s * w, r * 0.1 * s - c * w, 0.0013), (r * 0.82 * c + s * w * 0.7, r * 0.82 * s - c * w * 0.7, 0.0013), (r * 0.82 * c - s * w * 0.7, r * 0.82 * s + c * w * 0.7, 0.0013), (r * 0.1 * c - s * w, r * 0.1 * s + c * w, 0.0013)], "paint", tint)
        if spokes:
            p.lathe([(r * 0.22, 0.0010), (r * 0.18, 0.0024), (0.0003, 0.0026)], "metal", 10, tint=dim(tint, 1.1))


def truck(p: Mesh, x: float, r: float = 0.0062, half: float = 0.0135) -> None:
    """Four wheels in a cast frame, springs in its middle."""
    for s in (-1, 1):
        for d in (-half, half):
            wheel(p, x + d, s, r)
        y0, y1 = sorted((s * (GAUGE / 2 + 0.0032), s * (GAUGE / 2 + 0.0046)))
        p.box((x - half - 0.004, y0, r - 0.0015), (x + half + 0.004, y1, r + 0.0018), "metal", BLACK)
        p.box((x - 0.006, y0, r - 0.0035), (x + 0.006, y1, r + 0.0042), "metal", dim(BLACK, 1.3))
        for d in (-half, half):
            p.box((x + d - 0.0024, min(y0, s * 0.0172), r - 0.0024), (x + d + 0.0024, max(y1, s * 0.0172), r + 0.0022), "metal", dim(BLACK, 1.2))


def hooks(p: Mesh, half: float, z: float = 0.0088, ends: Sequence[int] = (-1, 1)) -> None:
    for s in ends:
        x0, x1 = sorted((s * half, s * (half + HOOK)))
        p.box((x0, -0.0014, z - 0.0014), (x1, 0.0014, z + 0.0014), "metal", srgb("#4a3a30", "metal"))
        p.box((min(x1 if s > 0 else x0, (x1 if s > 0 else x0) - s * 0.003), -0.0026, z - 0.0022), (max(x1 if s > 0 else x0, (x1 if s > 0 else x0) - s * 0.003), 0.0026, z + 0.0022), "metal", srgb("#4a3a30", "metal"))


def engine(p: Mesh, dye: Tint = LINER, done: float = 1.0, lit: bool = True) -> None:
    """A small freight engine with three driven axles, ten metres long in earnest. done below 1: her boiler still bare brass, no cab, no rods on this side, the motor to be seen."""
    ready = done >= 1
    zc, r = 0.0335, 0.0122
    brass_ = BRASS if ready else srgb("#b8924c", "chrome")
    skin = ("paint", BLACK) if ready else ("chrome", srgb("#a8803c", "chrome"))
    # Frame, running boards, pilot
    p.box((-0.060, -0.0072, 0.0125), (0.066, 0.0072, 0.0185), "metal", BLACK if ready else (0.42, 0.42, 0.43, 0))
    for s in (-1, 1):
        y0, y1 = sorted((s * 0.0098, s * 0.0205))
        p.box((-0.036, y0, 0.0262), (0.058, y1, 0.0275), "paint" if ready else "chrome", BLACK if ready else brass_)
        if ready:
            p.box((-0.036, s * 0.0205 - 0.0002, 0.0266), (0.058, s * 0.0205 + 0.0002, 0.0273), "trim", (0.55, 0.52, 0.42, 0))
        p.tube([(0.058, s * 0.0155, 0.0268), (0.0665, s * 0.0155, 0.0165)], 0.0011, "metal", 5, BLACK if ready else (0.42, 0.42, 0.43, 0), caps=False)
    p.box((0.064, -0.0205, 0.0120), (0.0685, 0.0205, 0.0178), "paint", RED if ready else dim(RED, 0.9))
    for i in range(9):
        u = (i - 4) / 4
        p.tube([(0.0685, u * 0.0175, 0.0135), (0.0785 - 0.006 * abs(u), u * 0.0150, 0.0030)], 0.0009, "metal", 5, BLACK if ready else (0.42, 0.42, 0.43, 0), caps=False)
    p.tube([(0.0695, -0.0178, 0.0030), (0.0785, 0, 0.0030), (0.0695, 0.0178, 0.0030)], 0.0010, "metal", 5, BLACK if ready else (0.42, 0.42, 0.43, 0), caps=False)
    # Boiler: smoke box, barrel with its bands, fire box
    along(p, 0.030, zc, [(0.0003, 0.0318), (0.0055, 0.0312), (0.0098, 0.0290), (0.0104, 0.0275), (0.0128, 0.0272), (0.0131, 0.0262), (0.0131, 0.0)][::-1], "paint" if ready else "metal", srgb("#1e1e20", "paint") if ready else (0.40, 0.40, 0.41, 0), 24)
    along(p, -0.030, zc, [(r + 0.0012, 0.0), (r + 0.0010, 0.016), (r, 0.026), (r, 0.060)], *skin, 24)
    for x in (-0.012, 0.004, 0.018):
        along(p, x, zc, [(r + 0.0001, 0), (r + 0.0006, 0.0002), (r + 0.0006, 0.0014), (r + 0.0001, 0.0016)], "chrome", brass_, 24)
    along(p, 0.0608, zc, [(0.0030, 0.0), (0.0024, 0.0012), (0.0003, 0.0014)], "chrome", brass_, 14)
    for q in np.arange(6) * math.pi / 3:
        ball(p, (0.0592, 0.0088 * math.cos(q), zc + 0.0088 * math.sin(q)), 0.0008, "chrome", brass_, 6, 3)
    p.box((-0.034, -0.0092, 0.0185), (-0.012, 0.0092, 0.030), "metal", BLACK if ready else (0.40, 0.40, 0.41, 0))
    # On top of her: stack, bell in its yoke, sand, steam, whistle
    up = lambda x, prof, mat, tint, n=18: p.lathe([(a, zc + b) for a, b in prof], mat, n, (x, 0, 0), tint)
    up(0.047, [(0.0058, 0.0115), (0.0046, 0.0140), (0.0042, 0.0230), (0.0052, 0.0262), (0.0064, 0.0272), (0.0060, 0.0283), (0.0044, 0.0278), (0.0040, 0.0200)], "paint", srgb("#1e1e20", "paint"))
    up(0.012, [(0.0066, 0.0098), (0.0056, 0.0128), (0.0056, 0.0165), (0.0046, 0.0190), (0.0022, 0.0203), (0.0003, 0.0205)], skin[0], skin[1] if ready else brass_)
    up(-0.012, [(0.0076, 0.0095), (0.0064, 0.0128), (0.0064, 0.0180), (0.0052, 0.0208), (0.0025, 0.0222), (0.0003, 0.0224)], "chrome", brass_, 20)
    up(-0.0235, [(0.0014, 0.012), (0.0014, 0.0205), (0.0019, 0.021), (0.0019, 0.0235), (0.0003, 0.0242)], "chrome", brass_, 10)
    for s in (-1, 1):
        p.tube([(0.0285, s * 0.0050, zc + 0.0108), (0.0285, s * 0.0052, zc + 0.0195), (0.0285, 0, zc + 0.0205)], 0.0007, "chrome", 5, brass_, caps=False)
        p.tube([(-0.026, s * 0.0142, zc + 0.0035), (0.056, s * 0.0142, zc + 0.0035)], 0.0006, "chrome", 5, brass_, caps=False)  # hand rail
        for x in (-0.018, 0.008, 0.036, 0.054):
            p.tube([(x, s * 0.0120, zc + 0.0030), (x, s * 0.0143, zc + 0.0036)], 0.0008, "chrome", 5, brass_, caps=False)
    up(0.0285, [(0.0036, 0.0122), (0.0034, 0.0128), (0.0023, 0.0148), (0.0020, 0.0172), (0.0003, 0.0186)], "chrome", brass_, 14)
    # Her lamp, before the stack, on a bracket
    p.box((0.0555, -0.0042, zc + 0.0118), (0.0640, 0.0042, zc + 0.0128), "metal", BLACK)
    along(p, 0.0565, zc + 0.0172, [(0.0003, 0.0), (0.0040, 0.0002), (0.0044, 0.0010), (0.0044, 0.0068), (0.0048, 0.0070), (0.0048, 0.0078), (0.0042, 0.0080)], "metal", BLACK if ready else brass_, 16)
    if lit:
        along(p, 0.0565, zc + 0.0172, [(0.0042, 0.0076), (0.0022, 0.0088), (0.0002, 0.0091)], "lit", glow("#ffcf80", 7.5), 14)
    else:
        along(p, 0.0565, zc + 0.0172, [(0.0042, 0.0076), (0.0022, 0.0088), (0.0002, 0.0091)], "glass_dark", (0.8, 0.8, 0.8, 0), 14)
    # Cylinders, wheels, rods
    for s in (-1, 1):
        y0, y1 = sorted((s * 0.0122, s * 0.0218))
        with at(p, (0.0535, (y0 + y1) / 2, 0.0142), 90, pitch=90):
            p.lathe([(0.0003, -0.0095), (0.0058, -0.0092), (0.0060, -0.0082), (0.0052, -0.0078), (0.0052, 0.0078), (0.0060, 0.0082), (0.0058, 0.0092), (0.0003, 0.0095)], "metal" if ready else "chrome", 14, tint=BLACK if ready else brass_)
        p.box((0.0465, y0 + 0.001, 0.0185), (0.0605, y1 - 0.001, 0.0262), "metal" if ready else "chrome", BLACK if ready else brass_, skip="b")
        for x in (-0.024, 0.0005, 0.025):
            if ready or x > -0.02:
                wheel(p, x, s, 0.0112, dye if ready else RED, 10)
        wheel(p, 0.0595, s, 0.0062, BLACK, 0) if ready else None
        y = s * (GAUGE / 2 + 0.0042)
        if ready:
            for a, b, w, d in (((-0.024, 0.0068), (0.025, 0.0068), 0.0013, 0.0), ((0.0005, 0.0068), (0.046, 0.0142), 0.0011, s * 0.0014)):
                v = np.array([(q[0], y + d + e, q[1] + k) for q in (a, b) for e, k in ((-0.0005, -w), (0.0005, -w), (0.0005, w), (-0.0005, w))])
                p.add(v, [(0, 3, 7, 4), (1, 5, 6, 2), (3, 2, 6, 7), (0, 4, 5, 1), (0, 1, 2, 3), (4, 7, 6, 5)], "chrome", (0.5, 0.5, 0.5, 0))
            for x in (-0.024, 0.0005, 0.025):
                with at(p, (x, y, 0.0068), 0 if s < 0 else 180, pitch=90):
                    p.lathe([(0.0022, -0.0006), (0.0022, 0.0009), (0.0003, 0.0012)], "chrome", 10, tint=(0.5, 0.5, 0.5, 0))
    if ready:  # the cab: sides cut out, a window in front on each side, a roof bent over it, warm inside
        x0, x1, w, z0, z1 = -0.060, -0.034, 0.0208, 0.0185, 0.0555
        for s in (-1, 1):
            y0, y1 = sorted((s * w, s * (w - 0.0011)))
            for q in ((x0, z0, x1, 0.0375), (x0, 0.0375, x0 + 0.0035, z1), (x1 - 0.0035, 0.0375, x1, z1), (x0 + 0.0035, 0.0500, x1 - 0.0035, z1), (x0 + 0.0125, 0.0375, x0 + 0.0143, 0.0500)):
                p.box((q[0], y0, q[1]), (q[2], y1, q[3]), "paint", dye)
            quad_ = [(x0 + 0.0022, s * (w + 0.0002), 0.0205), (x1 - 0.0022, s * (w + 0.0002), 0.0205), (x1 - 0.0022, s * (w + 0.0002), 0.0212), (x0 + 0.0022, s * (w + 0.0002), 0.0212)]
            for dz in (0.0, 0.0150):
                p.poly([(a, b, c + dz) for a, b, c in quad_][:: 1 if s < 0 else -1], "trim", (0.55, 0.50, 0.32, 0))
            with at(p, (0, s * (w + 0.0003), 0), 0 if s < 0 else 180):
                write(p, "20", -s * -0.047 if s < 0 else 0.047, 0.0250, 0.0072, (0.56, 0.51, 0.34, 0), -0.0002, 0.16, mat="trim", middle=True)
            edge = [(x0 + 0.0011, z0 + 0.0014 + 0.0031 * i) for i in range(12)] + [(x1 - 0.0011, z0 + 0.0014 + 0.0031 * i) for i in range(12)] + [(x0 + 0.0042 + 0.0031 * i, 0.0364) for i in range(6)]
            rivets(p, edge, s * w, s, dim(dye, 1.25))
        p.box((x1 - 0.0011, -w, z0), (x1, w, z1), "paint", dye)
        for s in (-1, 1):
            q = [(x1 + 0.0002, s * 0.0148 - 0.0030, 0.043), (x1 + 0.0002, s * 0.0148 + 0.0030, 0.043), (x1 + 0.0002, s * 0.0148 + 0.0030, 0.052), (x1 + 0.0002, s * 0.0148 - 0.0030, 0.052)]
            p.poly(q, "lit", glow("#ffb050", 0.5))
        p.box((x0, -w + 0.0011, z0), (x1, w - 0.0011, z0 + 0.0008), "metal", IRON)
        q = [(x1 - 0.0013, w - 0.002, 0.024), (x1 - 0.0013, -w + 0.002, 0.024), (x1 - 0.0013, -w + 0.002, 0.053), (x1 - 0.0013, w - 0.002, 0.053)]
        p.poly(q, "lit", glow("#ff9a40", 0.22))
        u = np.linspace(-1, 1, 13)
        arch = np.c_[u * (w + 0.0022), z1 - 0.0005 + 0.0062 * (1 - np.abs(u) ** 2.2)]
        v = np.vstack([np.c_[np.full(13, x), arch] for x in (x0 - 0.0050, x1 + 0.0022)])
        p.add(v, [(i, i + 1, 14 + i, 13 + i)[::-1] for i in range(12)], "metal", srgb("#26262a", "metal"), smooth=True)
        p.add(v - (0, 0, 0.0009), [(i, i + 1, 14 + i, 13 + i) for i in range(12)], "metal", dim(BLACK, 0.8), smooth=True)
        for k, s in ((0, 1), (13, -1)):
            p.add(np.vstack([v[k : k + 13], v[k : k + 13] - (0, 0, 0.0009)]), [(i, i + 1, 14 + i, 13 + i)[::s] for i in range(12)], "metal", BLACK)
    else:  # the motor on its cradle, and the wires that go to it
        p.bevel_box((-0.052, -0.0068, 0.0190), (-0.034, 0.0068, 0.0340), 0.0014, "metal", (0.36, 0.36, 0.38, 0))
        with at(p, (-0.0545, 0, 0.0265), 90, pitch=90):
            p.lathe([(0.0003, -0.0080), (0.0010, -0.0078), (0.0010, -0.0045), (0.0052, -0.0042), (0.0060, -0.0030), (0.0060, 0.0012), (0.0052, 0.0022)], "metal", 16, tint=srgb("#a85524", "metal"))
        for i, c in enumerate(("#a82020", "#1c1c20", "#c8a020")):
            y, k = -0.004 + 0.004 * i, math.sin(i * 2.4)
            p.tube([(-0.040, y, 0.0335), (-0.044, y * 1.5, 0.0450 + 0.002 * k), (-0.058, y * 2.4, 0.0500 + 0.003 * k), (-0.071, y * 3.2 + 0.003 * k, 0.0360), (-0.079 + 0.003 * k, y * 4, 0.0150 + 0.004 * k)], 0.0006, "plastic", 5, srgb(c, "plastic"), caps=False)
    hooks(p, 0.060, ends=(-1,))


def tender(p: Mesh, dye: Tint = LINER) -> None:
    """Water below, coal on top; a lamp behind."""
    h, w = 0.036, 0.0195
    p.box((-h, -w, 0.0125), (h, w, 0.0150), "metal", BLACK)
    p.box((-h + 0.0015, -w + 0.0010, 0.0150), (h - 0.0015, w - 0.0010, 0.0395), "paint", dye, skip="bt")
    for s in (-1, 1):
        y = s * (w - 0.0008)
        for z in (0.0175, 0.0365):
            rivets(p, [(-h + 0.0045 + 0.0052 * i, z - 0.0011 if z < 0.03 else z + 0.0017) for i in range(13)], y - s * 0.0002, s, dim(dye, 1.25))
            p.poly([(-h + 0.004, y, z), (h - 0.004, y, z), (h - 0.004, y, z + 0.0007), (-h + 0.004, y, z + 0.0007)][:: 1 if s < 0 else -1], "trim", (0.55, 0.50, 0.32, 0))
        rivets(p, [(x, 0.0205 + 0.0031 * i) for x in (-h + 0.0026, -0.0085, 0.0125, h - 0.0026) for i in range(5)], y - s * 0.0002, s, dim(dye, 1.25))
    p.box((-h + 0.0015, -w + 0.0010, 0.0385), (-0.008, w - 0.0010, 0.0398), "metal", BLACK, skip="b")  # the water hatch's deck
    p.lathe([(0.0055, 0.0398), (0.0055, 0.0418), (0.0003, 0.0425)], "metal", 14, (-0.022, 0, 0), BLACK)
    rng = np.random.default_rng(4)
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    z = 0.0385 + 0.0085 * np.sin(math.pi * u) ** 0.7 * np.sin(math.pi * v) ** 0.7 + rng.uniform(-0.0014, 0.0014, u.shape) * (u > 0) * (u < 1) * (v > 0) * (v < 1)
    p.add(np.c_[(-0.008 + (h - 0.0095) * u + 0.0 * v).ravel(), ((v - 0.5) * 2 * (w - 0.001)).ravel(), z.ravel()], [(j * 9 + i, j * 9 + i + 1, (j + 1) * 9 + i + 1, (j + 1) * 9 + i) for j in range(8) for i in range(8)], "rubber", (0.42, 0.42, 0.45, 0))
    truck(p, -0.020), truck(p, 0.020)
    hooks(p, h)


def deck(p: Mesh, h: float, w: float, tint: Tint) -> None:
    """Under every car: sills, two trucks, a brake cylinder, the couplings."""
    p.box((-h, -w, 0.0128), (h, w, 0.0152), "metal", tint)
    p.box((-h + 0.004, -0.003, 0.0095), (h - 0.004, 0.003, 0.0128), "metal", BLACK, skip="t")
    p.box((-0.008, 0.0045, 0.0085), (0.007, 0.0095, 0.0128), "metal", BLACK, skip="t")
    for x in (-h + 0.023, h - 0.023):
        truck(p, x, 0.0060)
    hooks(p, h)


def boxcar(p: Mesh, dye: Tint | None = None) -> None:
    t = dye or srgb("#6e2f22", "paint")
    h, w, z0, z1 = 0.074, 0.0205, 0.0152, 0.0560
    deck(p, h, w, BLACK)
    p.box((-h, -w, z0), (h, w, z1), "paint", t, skip="bt")
    for s in (-1, 1):
        with at(p, (0, s * w, 0), 0 if s < 0 else 180):
            for i in range(15):  # ribs, but for the door's place
                x = -h + 0.004 + (2 * h - 0.008) * i / 14
                if abs(x + 0.004) > 0.020:
                    p.box((x - 0.0006, -0.0008, z0 + 0.001), (x + 0.0006, 0, z1 - 0.001), "paint", dim(t, 1.12), skip="kbt")
            p.box((-0.018, -0.0014, z0 + 0.002), (0.013, 0, z1 - 0.003), "paint", dim(t, 0.9), skip="k")
            for z in (z0 + 0.0005, z1 - 0.0025):
                p.box((-0.021, -0.0020, z), (0.036, 0, z + 0.0014), "metal", BLACK, skip="k")
            p.box((0.009, -0.0024, 0.032), (0.0105, -0.0014, 0.040), "metal", IRON, skip="k")
            write(p, "20", -0.055, 0.041, 0.0078, (0.55, 0.53, 0.46, 0), -0.0011, 0.15, mat="trim")
            quad(p, 0.040, 0.030, 0.066, 0.0312, "trim", (0.5, 0.48, 0.42, 0), -0.0011)
            quad(p, 0.040, 0.026, 0.058, 0.0272, "trim", (0.5, 0.48, 0.42, 0), -0.0011)
    u = np.linspace(-1, 1, 7)
    arch = np.c_[u * (w + 0.0014), z1 + 0.0045 * (1 - np.abs(u) ** 1.6)]
    v = np.vstack([np.c_[np.full(7, x), arch] for x in (-h - 0.001, h + 0.001)])
    p.add(v, [(7 + i, 8 + i, i + 1, i) for i in range(6)], "metal", srgb("#4a4a4c", "metal"), smooth=True)
    p.poly(v[:7][::-1], "paint", dim(t, 0.9)), p.poly(v[7:], "paint", dim(t, 0.9))
    p.box((-h - 0.003, -0.003, z1 + 0.0050), (h + 0.003, 0.003, z1 + 0.0062), "wood_raw", srgb("#6a5a48", "wood_raw"))
    for s in (-1, 1):  # ladders at its corners
        for i in range(6):
            z = z0 + 0.004 + 0.0062 * i
            p.box((s * (h - 0.009) - 0.003, -s * w - (0.0022 if s > 0 else -0.0012), z), (s * (h - 0.009) + 0.003, -s * w - (0.0012 if s > 0 else -0.0022), z + 0.0008), "metal", IRON)


def gondola(p: Mesh, dye: Tint | None = None, load: Callable[[Mesh], None] | None = None) -> None:
    """Open on top, for whatever has to go from one room to the other. load: put in at the floor."""
    t = dye or srgb("#4b5a66", "paint")
    h, w, z0, z1 = 0.074, 0.0212, 0.0152, 0.0345
    deck(p, h, w, BLACK)
    for lo, hi in (((-h, -w), (h, -w + 0.0011)), ((-h, w - 0.0011), (h, w)), ((-h, -w + 0.0011), (-h + 0.0011, w - 0.0011)), ((h - 0.0011, -w + 0.0011), (h, w - 0.0011))):
        p.box((*lo, z0), (*hi, z1), "paint", t, skip="b")
    p.poly([(-h, -w, z0 + 0.0004), (h, -w, z0 + 0.0004), (h, w, z0 + 0.0004), (-h, w, z0 + 0.0004)], "wood_raw", srgb("#5a4a3a", "wood_raw"))
    for s in (-1, 1):
        with at(p, (0, s * w, 0), 0 if s < 0 else 180):
            for i in range(11):
                x = -h + 0.003 + (2 * h - 0.006) * i / 10
                p.box((x - 0.0007, -0.0012, z0), (x + 0.0007, 0, z1), "paint", dim(t, 1.12), skip="kb")
            p.box((-h, -0.0014, z1 - 0.0014), (h, 0.0011, z1 + 0.0002), "paint", dim(t, 1.05), skip="b")
            write(p, "20", -0.0125, 0.0225, 0.0066, (0.55, 0.53, 0.46, 0), -0.0004, 0.15, mat="trim")
    if load:
        with at(p, (0, 0, z0 + 0.0006)):
            load(p)


def flatcar(p: Mesh) -> None:
    h, w = 0.074, 0.0208
    deck(p, h, w, srgb("#5a2a20", "metal"))
    for i in range(21):
        x = -h + 2 * h * (i + 0.5) / 21
        p.box((x - 0.0032, -w, 0.0152), (x + 0.0032, w, 0.0164), "wood_raw", dim(srgb("#7a6248", "wood_raw"), 0.85 + 0.3 * ((i * 7) % 5) / 5), skip="b")
    for s in (-1, 1):
        for i in range(8):
            x = -h + 0.008 + (2 * h - 0.016) * i / 7
            p.box((x - 0.001, s * w - 0.0006, 0.0132), (x + 0.001, s * w + 0.0014 if s > 0 else s * w + 0.0006, 0.0152), "metal", BLACK)


def caboose(p: Mesh) -> None:
    """The one that comes last, with a lamp on inside, a stove pipe, and two red markers behind."""
    t = srgb("#92281e", "paint")
    h, w, z0, z1 = 0.050, 0.0205, 0.0152, 0.0500
    deck(p, h + 0.008, w, BLACK)
    p.box((-h + 0.006, -w, z0), (h - 0.006, w, z1), "paint", t, skip="bt")
    p.box((-0.016, -w + 0.0015, z1), (0.012, w - 0.0015, z1 + 0.0155), "paint", t, skip="bt")
    for s in (-1, 1):
        with at(p, (0, s * w, 0), 0 if s < 0 else 180):
            for x in (-0.032, 0.026):
                quad(p, x - 0.0055, 0.0300, x + 0.0055, 0.0410, "trim", (0.52, 0.5, 0.42, 0), -0.0004)
                quad(p, x - 0.0044, 0.0310, x + 0.0044, 0.0400, "lit", glow("#ffb050", 0.9), -0.0008)
            for i in range(17):
                x = -h + 0.008 + (2 * h - 0.016) * i / 16
                quad(p, x - 0.0002, z0, x + 0.0002, z1, "paint", dim(t, 0.55), -0.0002)
            write(p, "20", -0.0045, 0.0245, 0.0085, (0.56, 0.52, 0.36, 0), -0.0005, 0.16, mat="trim", middle=False)
        with at(p, (0, s * (w - 0.0015), 0), 0 if s < 0 else 180):
            for x in (-0.009, 0.005) if s < 0 else (-0.005, 0.009):
                quad(p, x - 0.0036, z1 + 0.0050, x + 0.0036, z1 + 0.0125, "lit", glow("#ffb050", 0.9), -0.0004)
    for x0, x1, ww, z in ((-h - 0.004, h + 0.004, w + 0.0018, z1), (-0.0185, 0.0145, w + 0.0002, z1 + 0.0155)):
        u = np.linspace(-1, 1, 7)
        arch = np.c_[u * ww, z + 0.0040 * (1 - np.abs(u) ** 1.7)]
        v = np.vstack([np.c_[np.full(7, x), arch] for x in (x0, x1)])
        p.add(v, [(7 + i, 8 + i, i + 1, i) for i in range(6)], "metal", srgb("#2c2c30", "metal"), smooth=True)
        p.poly(v[:7][::-1], "metal", BLACK), p.poly(v[7:], "metal", BLACK)
        p.poly([(x0, -ww, z - 0.0003), (x0, ww, z - 0.0003), (x1, ww, z - 0.0003), (x1, -ww, z - 0.0003)], "metal", BLACK)
    p.tube([(0.026, 0.008, z1 + 0.002), (0.026, 0.008, z1 + 0.017)], 0.0014, "metal", 8, BLACK)
    p.lathe([(0.0014, z1 + 0.0165), (0.0030, z1 + 0.0172), (0.0003, z1 + 0.0192)], "metal", 10, (0.026, 0.008, 0), BLACK)
    for s in (-1, 1):  # platforms, their railings
        x = s * (h + 0.006)
        for y in (-w + 0.001, -0.007, 0.007, w - 0.001):
            p.tube([(x, y, 0.0152), (x, y, 0.0285)], 0.0006, "metal", 5, BLACK, caps=False)
        for z in (0.0285, 0.0225):
            p.tube([(x, -w + 0.001, z), (x, w - 0.001, z)], 0.0006, "metal", 5, BLACK, caps=False)
        p.box((s * (h - 0.006) - 0.0005, -0.0055, z0), (s * (h - 0.006) + 0.0005, 0.0055, z1 - 0.004), "paint", dim(t, 0.7))
    for s in (-1, 1):
        p.lathe([(0.0016, 0.0355), (0.0022, 0.0365), (0.0022, 0.0405), (0.0012, 0.0420), (0.0003, 0.0428)], "metal", 8, (-h + 0.0045, s * (w + 0.0014), 0), BLACK)
        ball(p, (-h + 0.0020, s * (w + 0.0014), 0.0385), 0.0016, "lit", (1.0, 0.05, 0.02, 0.7), 8, 4)


LONG = {"engine": (0.060, 0.0785), "tender": (0.036, 0.036), "boxcar": (0.074, 0.074), "gondola": (0.074, 0.074), "flatcar": (0.074, 0.074), "caboose": (0.058, 0.058)}
"""Of each, how far it reaches behind its middle and before it, without couplings."""


def stand(p: Mesh, piece: str, s: float, way: int, cars: Sequence[tuple[str, Callable[[Mesh], None]]]) -> None:
    """A train on a stretch of the line: its first piece's middle s metres along it, the others behind; way: 1 with the run, -1 against it."""
    x, last = s, None
    for name, fn in cars:
        if last is not None:
            x -= way * (LONG[last][0] + LONG[name][1] + 2 * HOOK - 0.003)
        c, yaw, climb = place(piece, x)
        with at(p, c, yaw + (0 if way > 0 else 180), roll=-climb * way):
            fn(p)
        last = name


def trains(a: Asset) -> None:
    """Out tonight: one that has stopped on the bridge over the hall, her lamp on, with nobody at the desk; bound for the kitchen."""
    p = a.near

    def parcels(q: Mesh) -> None:
        for x, y, w, d, h, turn, c, r in ((-0.045, 0.002, 0.030, 0.026, 0.024, 8, "#8a3a2a", "#d8c89a"), (-0.010, -0.002, 0.026, 0.030, 0.034, -10, "#c8b88a", "#7a2420"), (0.026, 0.001, 0.034, 0.028, 0.020, 5, "#3a5a48", "#d0c8b0"), (0.055, 0.0, 0.018, 0.022, 0.028, -14, "#8a8a80", "#a83a2a")):
            with at(q, (x, y, 0), turn):
                q.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", srgb(c, "paper"), skip="b")
                for lo, hi in (((-0.0012, -d / 2 - 0.0003), (0.0012, d / 2 + 0.0003)), ((-w / 2 - 0.0003, -0.0012), (w / 2 + 0.0003, 0.0012))):
                    q.box((*lo, 0), (*hi, h + 0.0003), "paper", srgb(r, "paper"), skip="b")
    stand(p, "stem", 1.35 + 0.62, 1, (("engine", engine), ("tender", tender), ("boxcar", boxcar), ("gondola", lambda q: gondola(q, load=parcels)), ("caboose", caboose)))
    c, _, _ = place("stem", 1.35 + 0.62 + 0.066)
    a.lamp("figure", (float(c[0]) + 0.05, float(c[1]), float(c[2]) + 0.05), 0.006, (1.0, 0.62, 0.25), 0.006, room="hall")


__all__ = ["LONG", "boxcar", "caboose", "engine", "flatcar", "gondola", "stand", "tender", "trains", "truck", "wheel"]
