"""The living room of the party: everything pushed to the walls and the floor given over to dancing. In the middle of it one pair of shoes. Axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from bliving import BLACK, STEEL_C
from forms import bend, loops, oblong, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from paplan import CEIL, FIRE, FLOOR, Y0
from pathings import (
    both_sides,
    chain,
    crown,
    drawn_back,
    glass,
    napkin,
    scatter,
    streamer,
)
from prints import framed, hang
from rooms import Room, fireplace
from small import eased, flex, ink, plugged
from things import (
    afghan,
    at,
    ball,
    dim,
    glow,
    grained,
    lamp_table,
    level,
    pillow,
    present,
    quad,
    rounded,
    sofa,
    table,
)
from trees import tree
from walls import on, outlet, register, switch

WALNUT: Tint = (0.56, 0.52, 0.48, 0.05)
BRASS = srgb("#a88a4a", "chrome")
TREE = (2.18, 3.42)


# --- The record
SPIN = (1.285, 0.93, 0.6957)
"""The middle of the record that turns, over the floor; it lies level. build_party.py tells the page ("spin")."""


def stereo(a: Asset) -> None:
    """A hi-fi in a long cabinet of 1966, as low as a bench and as heavy as a boat: loudspeakers behind woven cloth and slats at both ends, records between them, its lid propped open. Against the left wall, its front to the room."""
    p = a.near
    w, d, z0, z1 = 1.34, 0.46, 0.20, 0.72
    with on(p, "W", 1.05, 0.965), at(p, (0, -0.012, 0)):
        first = len(p.faces)
        a.solid_box(-w / 2, -d, w / 2, 0)
        for sx in (-1, 1):  # four turned legs, splayed, in brass shoes
            for y, e in ((-d + 0.06, -0.03), (-0.07, 0.03)):
                foot, head = np.array((sx * (w / 2 - 0.06), y + e, 0.0)), np.array((sx * (w / 2 - 0.10), y, z0))
                q = foot + (head - foot) * np.array([0, 0.22, 0.23, 1.0])[:, None]
                p.tube(q, [0.0115, 0.0135, 0.0145, 0.022], "walnut", 14, WALNUT)
                p.tube([foot, foot + (head - foot) * 0.17], [0.0118, 0.0142], "chrome", 14, BRASS)
        t = 0.018
        soft(p, (-w / 2, -d, z0), (w / 2, 0, z0 + t), 0.004, "walnut", WALNUT, "k")
        for x in (-w / 2, w / 2 - t):
            soft(p, (x, -d, z0 + t), (x + t, 0, z1), 0.003, "walnut", WALNUT, "kb")
        xs = (-w / 2 + t, -w / 2 + 0.40, w / 2 - 0.40, w / 2 - t)
        for x in xs[1:3]:
            p.box((x - t / 2, -d + 0.004, z0 + t), (x + t / 2, -0.01, z1 - 0.02), "walnut", dim(WALNUT, 0.9), skip="kbt")
        for i in (0, 2):  # cloth with a thread of gold in it, slats before it
            x0, x1 = xs[i] + (0 if i == 0 else t / 2), xs[i + 1] - (t / 2 if i == 0 else 0)
            quad(p, x0, z0 + t, x1, z1 - 0.024, "wool", srgb("#9a7f4e", "wool"), -d + 0.022)
            n = 9
            for k in range(n):
                x = x0 + (x1 - x0) * (k + 0.5) / n
                p.bevel_box((x - 0.0075, -d + 0.003, z0 + t), (x + 0.0075, -d + 0.02, z1 - 0.024), 0.002, "walnut", dim(WALNUT, 1 + 0.06 * math.sin(k * 3)))
        # Records on edge in the middle, leaning on one another, one drawn out by a hand
        quad(p, xs[1], z0 + t, xs[2], z1 - 0.02, "walnut", dim(WALNUT, 0.35), -0.05)
        own, x, k = np.random.default_rng(66), xs[1] + 0.012, 0
        while x < xs[2] - 0.085:
            thick = float(own.uniform(0.0034, 0.0056))
            out = 0.085 if k == 23 else float(own.uniform(-0.002, 0.004))
            dye = ink(str(own.choice(("#7a2a24", "#2a4668", "#c8b890", "#26452f", "#1c1c20", "#b86a2c", "#d8d2c0", "#5a3a5e", "#8a7a3c", "#a8323a", "#3a6a78"))))
            with at(p, (x, -d + 0.05 - out, z0 + t + 0.0004), roll=float(own.uniform(-0.6, 0.6)) + (6.5 if x > xs[2] - 0.13 else 0)):
                p.box((0, 0, 0), (thick - 0.0004, 0.31, 0.313), "paper", dye, skip="kb" if k in (0, 22, 23, 24) or x > xs[2] - 0.14 else "kblr")
                s = 0.05 + 0.11 * float(own.random())
                quad(p, thick * 0.32, s, thick * 0.6, s + 0.05 + 0.09 * float(own.random()), "paper", (0.78, 0.74, 0.62, 0) if sum(dye[:3]) < 0.9 else ink("#2a2622"), -0.0003)
            x, k = x + thick, k + 1
        # The top: at the right a lid that stays shut and carries glasses, in the middle and left the one that is up
        cut = w / 2 - 0.40
        soft(p, (cut, -d - 0.004, z1), (w / 2 + 0.004, 0, z1 + 0.02), 0.004, "walnut", WALNUT, "k")
        well = z1 - 0.048  # what is let in lies so deep
        for q in ([(-w / 2 + t, -d + 0.03, well), (cut, -d + 0.03, well), (cut, -0.03, well), (-w / 2 + t, -0.03, well)],):
            p.poly(q, "metal", srgb("#c8bfa8", "metal"))
        for lo, hi, skip in (((-w / 2 + t, -d, well), (cut, -d + 0.03, z1), "bkl"), ((-w / 2 + t, -0.03, well), (cut, 0, z1), "bkl")):
            p.box(lo, hi, "walnut", WALNUT, skip=skip)
        p.poly([(-w / 2 + t, -d + 0.03, well), (-w / 2 + t, -d + 0.03, z1), (cut, -d + 0.03, z1), (cut, -d + 0.03, well)][::-1], "walnut", dim(WALNUT, 0.8))
        p.poly([(cut, -d, well), (cut, -d, z1), (cut, 0, z1), (cut, 0, well)][::-1], "walnut", dim(WALNUT, 0.8))
        with at(p, (0, -0.004, z1 + 0.004), pitch=8):  # the lid, on a piano hinge, held by a brass stay
            soft(p, (-w / 2 + 0.002, -0.0, 0), (cut - 0.002, 0.018, d - 0.01), 0.004, "walnut", WALNUT)
            hang_at = (cut - 0.03, -0.002, 0.24)
            end = p.world(hang_at)
        q = np.linalg.inv(p.frames[-1]) @ np.r_[end, 1]
        p.tube([(cut - 0.012, -0.21, z1 + 0.002), (cut - 0.02, -0.15, z1 + 0.10), tuple(q[:3])], 0.0032, "chrome", 8, BRASS, caps=False)
        ball(p, (cut - 0.012, -0.21, z1 + 0.004), 0.006, "chrome", BRASS, 10, 6)
        grained(p, first)
        deck(a, well)
        # Dials at the left, one lit
        with at(p, (-w / 2 + 0.105, -d / 2, well)):
            soft(p, (-0.07, -0.17, 0), (0.07, 0.17, 0.006), 0.002, "metal", srgb("#8d8674", "metal"), "b")
            for y in (-0.12, -0.05, 0.02):
                p.lathe([(0.020, 0.006), (0.019, 0.008), (0.0165, 0.010), (0.016, 0.024), (0.014, 0.026), (0.0005, 0.026)], "plastic", 20, (0.0, y, 0), srgb("#d8ceb0", "plastic"))
                p.box((-0.0012, y, 0.0262), (0.0012, y + 0.014, 0.0268), "plastic", BLACK, skip="b")
            level(p, -0.05, 0.075, 0.05, 0.145, 0.0066, "lit", glow("#ffb050", 0.10))
            for k in range(9):
                level(p, -0.042 + 0.0105 * k, 0.085, -0.0412 + 0.0105 * k, 0.105 if k % 2 else 0.115, 0.0068, "plastic", BLACK)
        # Glasses on what lid there is; a sleeve on its edge against the wall
        scatter(p, ((0.34, -0.33), (0.45, -0.22), (0.57, -0.36), (0.60, -0.17)), z1 + 0.0205, 5)
        glass_ring(p, 0.40, -0.40, z1 + 0.0206, 3)
    with on(p, "W", 1.05, 1.47, 0.3):
        plugged(p, hue="#3a2c20")
    # Sleeves: one leans at the front of the cabinet, open; two lie before it
    with at(p, (1.050 + 0.012 + 0.46 + 0.0755, 1.42, 0.0005), 90, pitch=-13):  # its upper edge against the slats
        sleeve(p, "lp_winter")
    with at(p, (2.02, 0.92, 0.003), 24, pitch=-90):
        sleeve(p, "lp_country")


def deck(a: Asset, z: float) -> None:
    """A record changer: a plate that floats on springs, a spindle like a finger with a crook, the arm down in the groove. The disc is `record_lp` (tools/blue/brecord.py), or it could not turn."""
    p = a.near
    x, y = SPIN[1] - 0.965, -(SPIN[0] - 1.05 - 0.012)  # along this wall the cabinet's x is the plan's y
    with at(p, (x, y, z)):
        soft(p, (-0.19, -0.165, 0.004), (0.205, 0.165, 0.014), 0.004, "enamel", srgb("#cfc6ae", "enamel"), "b")
        p.lathe([(0.147, 0.0145), (0.150, 0.0165), (0.150, 0.0205), (0.147, 0.0225), (0.138, 0.0232), (0.0005, 0.0232)], "rubber", 48, tint=(0.8, 0.72, 0.62, 0))
        p.lathe([(0.1502, 0.0150), (0.1535, 0.0165), (0.1535, 0.0195), (0.1502, 0.0215)], "chrome", 48, tint=STEEL_C)
        p.tube([(0, 0, 0.022), (0, 0, 0.075), (0.0025, 0, 0.10), (0.0015, 0, 0.128)], [0.0036, 0.0036, 0.0034, 0.0022], "chrome", 10, STEEL_C)
        e = np.array((0.172, 0.105))
        end = 0.112 * np.array((math.cos(-0.75), math.sin(-0.75)))
        p.lathe([(0.024, 0.014), (0.023, 0.018), (0.015, 0.021), (0.0135, 0.036), (0.016, 0.039), (0.015, 0.047), (0.0005, 0.049)], "plastic", 20, (*e, 0), srgb("#4a3a2c", "plastic"))
        way = (end - e) / np.linalg.norm(end - e)
        off = np.array((-way[1], way[0]))
        pt = lambda s, o, h: (*(e + way * s * np.linalg.norm(end - e) + off * o), h)
        line = bend([pt(-0.18, 0, 0.044), pt(0.0, 0, 0.044), pt(0.5, 0.006, 0.041), pt(0.85, 0.004, 0.035), pt(1.0, 0, 0.0305)], 4)
        p.tube(line, np.interp(np.linspace(0, 1, len(line)), (0, 0.12, 0.2, 0.8, 1), (0.0105, 0.0105, 0.0052, 0.0048, 0.0072)), "plastic", 12, srgb("#d8ceb0", "plastic"))
        q = pt(1.0, 0, 0.0265)
        p.tube([(q[0], q[1], 0.030), (q[0], q[1], 0.0258)], 0.0008, "chrome", 5, STEEL_C)
        a.sound("music", (0, 0, 0.1))


def sleeve(p: Mesh, what: str) -> None:
    """A record's cover standing on its edge, 3 mm of card, worn white at the corners."""
    s = 0.3145
    p.box((-s / 2, -0.0028, 0), (s / 2, 0, s), "paper", (0.86, 0.83, 0.74, 0), skip="f")
    with at(p, (0, -0.0029, s / 2)):
        hang(p, "wares", what, s, s, 0.0)


def glass_ring(p: Mesh, x: float, y: float, z: float, n: int = 1) -> None:
    """Where a wet glass stood."""
    for k in range(n):
        c = np.array((x + 0.05 * k * math.cos(k * 2.0), y + 0.045 * k * math.sin(k * 2.6)))
        t = np.linspace(0.3 * k, 0.3 * k + 5.6, 29)
        v = np.vstack([np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t), np.full(29, z)] for r in (0.0305, 0.0322)])
        p.add(v, [(i, 29 + i, 30 + i, 1 + i) for i in range(28)], "walnut", (0.80, 0.76, 0.70, 0.0))


# --- What was pushed away
def green_sofa(a: Asset) -> None:
    """Theirs since the first of these evenings, green, now against the wall; somebody has just got up from every seat of it."""
    p = a.near
    with at(p, (6.075, 1.70, 0), -90):
        k = len(p.verts)
        sofa(p, np.random.default_rng(23), "green", 3, 2.05, "rolled", 0, fine=4)
        inv = np.linalg.inv(p.frames[-1])
        m = p.frames[-1]
        for i in range(k, len(p.verts)):  # the dents
            v = p.verts[i] @ inv[:3, :3].T + inv[:3, 3]
            for x, deep, r in ((-0.55, 0.030, 0.19), (0.02, 0.022, 0.17), (0.53, 0.034, 0.20)):
                on_seat = (np.abs(v[:, 2] - 0.45) < 0.05) & (v[:, 1] < 0.2)
                v[:, 2] -= deep * np.exp(-(((v[:, 0] - x) / r) ** 2 + ((v[:, 1] + 0.10) / 0.2) ** 2)) * on_seat
            p.verts[i] = v @ m[:3, :3].T + m[:3, 3]
        a.solid_box(-1.02, -0.43, 1.02, 0.45, 0.85)
        afghan(p, 0.44, 0.74, ("#d8ccb0", "#6d1f24", "#c89a40", "#2f5a48"))
        with at(p, (-0.74, 0.03, 0.44), 12, pitch=-15):
            pillow(p, 0.42, "cloth_plain", srgb("#8c2428", "cloth_plain"))
        with at(p, (0.06, -0.20, 0.448), 40):
            crown(p, "show", seed=4, squash=0.72)
    with at(p, (6.23, 3.03, 0)):
        table(p, 0.46, 0.46, 0.56, "walnut", shelf=True)
        a.solid_box(-0.21, -0.21, 0.21, 0.21)
        with at(p, (0.06, 0.05, 0.56)):
            lamp_table(a, "living", "green", 0.72, 0.36)
        scatter(p, ((-0.15, -0.15), (-0.06, -0.19), (0.05, -0.17), (-0.18, -0.03)), 0.5605, 41)
    outlet(p, "E", 6.55, 2.86)
    with on(p, "E", 6.55, 2.86, 0.3):
        q = plugged(p, hue="#5a4630")
    flex(p, [q, (6.50, 2.88, 0.16), (6.51, 2.93, 0.30), (6.50, 3.0, 0.52), (6.42, 3.06, 0.572), (6.33, 3.08, 0.566)], "#5a4630")


def rolled_rug(a: Asset) -> None:
    """The rug one does not dance on, rolled with its pile inward and tied in three places, under the window where it is nobody's way."""
    p = a.near
    x0, x1, y = 2.55, 4.85, 0.535
    n, turns, r0, r1 = 120, 4.4, 0.034, 0.138
    s = np.linspace(0, 1, n)
    ang = -math.pi / 2 - (1 - s) * turns * 2 * math.pi
    rad = r0 + (r1 - r0) * s
    spiral = np.c_[y + rad * np.cos(ang) * 1.05, r1 + 0.001 + rad * np.sin(ang) * 0.97]
    spiral = np.vstack([spiral, [(y + 0.05, 0.0055), (y + 0.115, 0.0052), (y + 0.165, 0.005)]])  # its end has come loose and lies
    d = np.gradient(spiral, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = np.c_[d[:, 1], -d[:, 0]]
    half = 0.0062
    back, pile = spiral + out * half, spiral - out * half  # outward its back
    m = len(spiral)
    dark, red, sand = srgb("#8a7458", "wool"), srgb("#6d2420", "wool"), srgb("#b39a6c", "wool")
    keep = np.r_[0, np.arange(n - 29, m)]  # of what is inside only its ends show
    xs = np.array([x0, x0 + 0.02, x0 + 0.10, x0 + 0.13, (x0 + x1) / 2, x1 - 0.13, x1 - 0.10, x1 - 0.02, x1])
    q = back[keep[1:]]
    v = np.array([(x + 0.004 * math.sin(i * 0.6), yy, zz) for x in xs for i, (yy, zz) in enumerate(q)])
    k = len(q)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    p.add(v, [(j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1)[::-1] for j in range(len(xs) - 1) for i in range(k - 1)], "wool", np.vstack([np.tile(dim(red if j in (1, 2, 6, 7) else dark, 1.0), (k, 1)) for j in range(len(xs))]), np.array([(x, w) for x in xs for w in run]), smooth=True)
    flat_ = pile[n - 1 :]  # the pile side of the loose end
    v = np.array([(x, *w) for x in (x0, x1) for w in flat_])
    j = len(flat_)
    p.add(v, [(i, j + i, j + i + 1, i + 1) for i in range(j - 1)], "wool", sand, smooth=True)
    for x, turn in ((x0, 1), (x1, -1)):  # the spiral at both ends, and a fringe
        e = np.vstack([np.c_[np.full(m, x), back], np.c_[np.full(m, x), pile]])
        p.add(e, [(i, i + 1, m + i + 1, m + i)[::turn] for i in range(m - 1)], "wool", np.vstack([np.tile(dark, (m, 1)), np.tile(sand, (m, 1))]))
        own = np.random.default_rng(7 + turn)
        for i in range(n - 44, m, 2):
            c = np.array((x, *spiral[i]))
            tip = c - (turn * float(own.uniform(0.025, 0.04)), float(own.normal(0, 0.008)), min(0.02, c[2] - 0.003) + float(own.uniform(-0.004, 0.0)))
            p.tube([c, (c + tip) / 2 - (0, 0, 0.001), tip], [0.0022, 0.0018, 0.0010], "wool", 4, sand, caps=False)
    for x in (x0 + 0.42, (x0 + x1) / 2 + 0.05, x1 - 0.38):  # washing line
        t = np.linspace(0, 2 * math.pi, 33)
        p.tube(np.c_[x + 0.006 * np.sin(t * 2), y + (r1 * 1.05 + 0.0075) * np.cos(t), np.maximum(r1 + (r1 * 0.97 + 0.0075) * np.sin(t), 0.0035)], 0.0028, "cloth_plain", 7, srgb("#d8d0b8", "cloth_plain"), caps=False)
        cordage = srgb("#d8d0b8", "cloth_plain")
        for s_ in (-1, 1):  # tied in a bow: two loops, two ends
            top = 2 * r1 * 0.985 + 0.004
            p.tube(bend([(x, y + 0.01, top + 0.002), (x + s_ * 0.035, y + 0.035, top + 0.010), (x + s_ * 0.062, y + 0.045, top - 0.006), (x + s_ * 0.045, y + 0.012, top - 0.001), (x, y + 0.008, top + 0.004)], 4), 0.0026, "cloth_plain", 6, cordage, caps=False)
            p.tube(bend([(x, y + 0.012, top + 0.003), (x + s_ * 0.022, y + 0.055, top - 0.006), (x + s_ * 0.034, y + 0.100, top - 0.050), (x + s_ * 0.030, y + 0.128, top - 0.100)], 3), 0.0026, "cloth_plain", 6, cordage)
        ball(p, (x, y + 0.010, 2 * r1 * 0.985 + 0.007), 0.0065, "cloth_plain", cordage, 9, 5)
    a.solid_box(x0, y - 0.14, x1, y + 0.14, 0.5)


# --- What nobody misses
def pump(p: Mesh, s: int, tint: Tint) -> None:
    """One lady's shoe for dancing, 24 cm: a low waisted heel, an open top, a strap undone. Toe toward -y, sole on z 0 under the ball. s: 1 the right one. Lofted from sections across the foot."""
    y = np.array([-0.121, -0.117, -0.108, -0.094, -0.074, -0.050, -0.022, 0.012, 0.045, 0.075, 0.098, 0.112, 0.118])
    half = np.array([0.004, 0.015, 0.024, 0.0315, 0.0365, 0.0385, 0.0370, 0.0320, 0.0275, 0.0268, 0.0262, 0.0205, 0.0075])
    under = np.interp(y, (-0.121, -0.09, -0.045, 0.0, 0.05, 0.085, 0.118), (0.007, 0.003, 0.0025, 0.014, 0.036, 0.0465, 0.048))
    mid = 0.007 * s * np.interp(y, (-0.121, -0.06, 0.02, 0.118), (-0.55, 0.35, 0.3, 0.0))
    top = np.interp(y, (-0.121, -0.112, -0.095, -0.072, -0.055, -0.02, 0.04, 0.085, 0.118), (0.014, 0.027, 0.036, 0.043, 0.036, 0.045, 0.068, 0.088, 0.103))
    n = 11  # points up each side from the sole's edge
    q = np.linspace(0, 1, n)
    rows_out, rows_in = [], []
    for yy, h, u, c, t in zip(y, half, under, mid, top, strict=True):
        shut = yy < -0.068
        prof = []
        for k in q:
            if shut:  # the vamp goes right over the toes
                g = k * math.pi / 2
                prof.append((h * math.cos(g) ** 0.75, u + (t - u) * math.sin(g) ** 0.9))
            else:  # sides only, leaning in a little
                prof.append((h * (1 + 0.05 * math.sin(k * math.pi) - 0.13 * k * k), u + (t - u) * k))
        left = [(c - a, yy, b) for a, b in prof]
        right = [(c + a, yy, b) for a, b in prof[::-1]]
        rows_out.append([*left, *right])
        thin = 0.0018
        rows_in.append([(c - max(a - thin, 0), yy, b - (thin if shut else 0)) for a, b in prof] + [(c + max(a - thin, 0), yy, b - (thin if shut else 0)) for a, b in prof[::-1]])
    m, r = 2 * n, len(y)
    o, i_ = np.array(rows_out).reshape(-1, 3), np.array(rows_in).reshape(-1, 3)
    opens = lambda j, i: i == n - 1 and max(y[j], y[j + 1]) > -0.066
    f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(r - 1) for i in range(m - 1) if not opens(j, i)]
    lining = srgb("#c8b292", "cloth_plain")
    p.add(o, f, "car", tint, smooth=True)
    p.add(i_, [g[::-1] for g in f], "cloth_plain", lining, smooth=True)
    edge = [*(j * m + n - 1 for j in range(r - 1, -1, -1) if y[j] > -0.075), *(j * m + n for j in range(r) if y[j] > -0.075)]
    p.tube(np.vstack([o[edge], o[edge[:1]]]), 0.0012, "car", 6, dim(tint, 1.15), caps=False)
    # Sole outside and in, the welt between
    foot = np.array([[(c - h, yy, u) for yy, h, u, c in zip(y, half, under, mid, strict=True)], [(c + h, yy, u) for yy, h, u, c in zip(y, half, under, mid, strict=True)]])
    v = np.vstack([foot[0], foot[1]])
    p.add(v - (0, 0, 0.0022), [(j, j + 1, r + j + 1, r + j)[::-1] for j in range(r - 1)][::1], "plastic", srgb("#6a4a30", "plastic"), smooth=True)
    p.add(v - (0, 0, 0.0022), [(j, j + 1, r + j + 1, r + j) for j in range(r - 1)], "plastic", srgb("#6a4a30", "plastic"), smooth=True)
    p.add(v + (0, 0, 0.0016), [(j, r + j, r + j + 1, j + 1) for j in range(r - 1)], "cloth_plain", dim(lining, 0.92), smooth=True)
    p.tube(np.vstack([foot[0], foot[1][::-1], foot[0][:1]]) - (0, 0, 0.0008), 0.0021, "plastic", 6, srgb("#2a1c14", "plastic"), caps=False)
    ring = lambda z, w, d, c: np.array([(w * math.cos(g), c + d * math.sin(g) * (1.0 if math.sin(g) > 0 else 0.86), z) for g in np.arange(14) / 14 * 2 * math.pi])  # the heel, drawn in at its waist
    loops(p, [ring(0.0, 0.0125, 0.0125, 0.094), ring(0.004, 0.0122, 0.0122, 0.094), ring(0.016, 0.0115, 0.0118, 0.0935), ring(0.030, 0.0155, 0.0155, 0.092), ring(0.0465, 0.0225, 0.022, 0.089)], "car", tint)
    p.poly(ring(0.0, 0.0125, 0.0125, 0.094)[::-1], "rubber", PLAIN)
    a, b = o[(r - 4) * m + n - 1], o[(r - 4) * m + n]  # the strap, thrown forward over the shoe
    line = bend([a, a + (0.004, -0.02, 0.022), a + (0.022, -0.05, 0.026), a + (0.042, -0.078, 0.004), a + (0.05, -0.10, -0.018)], 4)
    for k in (-1, 1):
        w = np.array((0.0, 0.0034, 0.0))
        g = np.vstack([line - w, line + w])
        c = len(line)
        p.add(g, [(j, j + 1, c + j + 1, c + j)[::k] for j in range(c - 1)], "car", dim(tint, 0.95 if k > 0 else 0.7), smooth=True)
    with at(p, tuple(b), yaw=90):
        p.bevel_box((-0.005, -0.002, -0.004), (0.005, 0.0005, 0.004), 0.001, "chrome", BRASS)


def floor_lamp(a: Asset) -> None:
    """In the corner by the drape: a brass pole, a milk glass bowl that throws its light at the ceiling, three small shades under it, one on."""
    p = a.near
    x, y = 1.93, 0.50
    with at(p, (x, y, 0)):
        p.lathe([(0.135, 0.0), (0.137, 0.008), (0.128, 0.018), (0.050, 0.030), (0.022, 0.046), (0.0145, 0.075), (0.0125, 0.30), (0.0125, 0.62), (0.020, 0.64), (0.0125, 0.66), (0.0115, 1.38), (0.026, 1.40), (0.030, 1.415), (0.014, 1.43)], "chrome", 24, tint=BRASS)
        p.lathe([(0.014, 1.43), (0.040, 1.445), (0.085, 1.475), (0.118, 1.52), (0.132, 1.575), (0.134, 1.578), (0.1305, 1.576), (0.112, 1.522), (0.078, 1.482), (0.0005, 1.452)], "lit", 32, tint=glow("#ffcb88", 0.55))
        ball(p, (0, 0, 1.51), 0.030, "lit", glow("#ffe2b0", 5), 14, 9)
        a.lamp("table", (0, 0, 1.56), 0.22, size=0.05, room="living")
        a.solid_circle((0, 0), 0.10)
    with on(p, "W", 1.05, 0.235, 0.3):
        q = plugged(p, hue="#4a3a28")
    flex(p, [q, (1.10, 0.235, 0.10), (1.18, 0.225, 0.006), (1.55, 0.24, 0.006), (1.80, 0.38, 0.006), (1.855, 0.44, 0.012)], "#4a3a28")


def shoes(p: Mesh) -> None:
    """In the middle of the floor: one stands as it was stepped out of, one has fallen over; about them the marks of an evening."""
    red = srgb("#8e1a22", "car")
    with at(p, (3.62, 2.02, 0.0022), 152):
        pump(p, 1, red)
    with at(p, (3.86, 1.86, 0.037), 58), at(p, roll=94):
        pump(p, -1, red)
    own = np.random.default_rng(19)
    for i in range(34):  # rubber and wax: short curves, most of them round the middle
        c = np.array((3.75, 2.0)) + own.normal(0, (0.75, 0.42))
        if not (1.7 < c[0] < 5.3 and 1.0 < c[1] < 3.0):
            continue
        r, g, long = float(own.uniform(0.1, 0.5)), float(own.uniform(0, 6.28)), float(own.uniform(0.1, 0.5))
        t = g + np.linspace(0, long, 7)
        w = 0.0024 * np.sin(np.linspace(0.15, math.pi - 0.15, 7))
        mid = np.c_[r * np.cos(t), r * np.sin(t)] - (r * math.cos(g), r * math.sin(g)) + c
        rad = np.c_[np.cos(t), np.sin(t)]
        v = np.vstack([np.c_[mid - rad * w[:, None], np.full(7, 0.0009)], np.c_[mid + rad * w[:, None], np.full(7, 0.0009)]])
        p.add(v, [(j, 7 + j, 8 + j, j + 1) for j in range(6)], "oak", (0.20, 0.17, 0.15, 0.1) if i % 3 else (0.62, 0.64, 0.66, 0.2))


# --- The silly presents
def swap(a: Asset) -> None:
    """Everybody brings one thing nobody would buy, and draws a number out of a hat. Half are unwrapped. The toaster is the couple's, their third."""
    p = a.near
    rng = np.random.default_rng(1977)
    for x, y, yaw, w, d, h, paper in ((1.66, 2.72, 12, 0.36, 0.28, 0.17, 1), (1.99, 2.50, -20, 0.26, 0.22, 0.24, 4), (2.92, 3.62, 30, 0.40, 0.18, 0.12, 6), (2.86, 3.24, -8, 0.24, 0.24, 0.20, 2), (1.42, 3.05, 40, 0.30, 0.22, 0.11, 0)):
        with at(p, (x, y, 0.0), yaw):
            present(p, w, d, h, rng, paper)
    with at(p, (2.36, 2.52, 0), -14):  # perfect, silver, edges like knives: nobody dares
        soft(p, (-0.15, -0.11, 0), (0.15, 0.11, 0.26), 0.0028, "metal", srgb("#c9ccd2", "metal"), "b")
        from pathings import bow as tie
        for q in ((-0.151, 0.151, 0), (-0.111, 0.111, 90)):
            with at(p, (0, 0, 0), q[2]):
                r, t = q[1], 0.0016
                y1 = 0.012
                v = [(u, s * y1, z) for s in (-1, 1) for u, z in ((-r - t, 0.0), (-r - t, 0.26), (-r + 0.004, 0.2622), (r - 0.004, 0.2622), (r + t, 0.26), (r + t, 0.0))]
                p.add(np.array(v), [(i, 6 + i, 7 + i, i + 1)[::-1] for i in range(5)], "plastic", srgb("#e4e6ea", "plastic"))
        with at(p, (0, 0, 0.266), 20, pitch=-90):
            tie(p, 0.062, srgb("#e4e6ea", "plastic"), srgb("#e4e6ea", "plastic"), 0.024, np.random.default_rng(4), 1.3)
    toaster_box(p, 2.62, 2.80, 24)
    hat(p, 3.05, 2.86)
    with at(p, (2.70, 2.42, 0), 62):  # half out of its paper: a fish on a plaque
        unwrapped(p)


def toaster_box(p: Mesh, x: float, y: float, yaw: float) -> None:
    """Out of its paper and shut again at once."""
    with at(p, (x, y, 0), yaw):
        w, d, h = 0.32, 0.20, 0.215
        soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.0022, "paper", ink("#d8cfb4"), "b")
        for s in (0, 180):
            with at(p, (0, 0, 0), s):
                quad(p, -w / 2 + 0.002, 0.004, w / 2 - 0.002, 0.05, "paper", ink("#a8321e"), -d / 2 - 0.0006)
                with at(p, (0, -d / 2 - 0.0008, 0.127)):  # the picture on it: two slots, a lever, toast coming up
                    chrome, dark = ink("#a9adb0"), ink("#3a3430")
                    o = oblong(-0.075, -0.045, 0.075, 0.03, (0.012, 0.03, 0.03, 0.012), 5)
                    for k in (-0.035, 0.03):
                        p.poly([(k - 0.026, -0.0001, 0.015), (k + 0.026, -0.0001, 0.015), (k + 0.026, -0.0001, 0.052), (k + 0.018, -0.0001, 0.06), (k - 0.018, -0.0001, 0.06), (k - 0.026, -0.0001, 0.052)], "paper", ink("#c08a48"))
                    p.poly([(u, -0.0004, v) for u, v in o], "paper", chrome)
                    quad(p, -0.075, -0.052, 0.075, -0.040, "paper", dark, -0.0006)
                    quad(p, 0.079, -0.02, 0.089, -0.008, "paper", dark, -0.0004)
        for q in (-1, 1):  # its tape has been slit
            level(p, -w / 2 + 0.002, q * 0.002 - 0.02 * (q < 0), w / 2 - 0.002, q * 0.002 + 0.02 * (q > 0), h + 0.0006, "paper", ink("#b89a68"))
    for i, (u, v) in enumerate(((0.68, -0.40), (0.82, 0.36))):  # thrown over the shoulder
        with at(p, (x + u, y + v, 0), 40 * i):
            torn_paper(p, 0.15, "#2f5f8c", 3 + i)


def torn_paper(p: Mesh, r: float, dye: str, seed: int) -> None:
    """A sheet somebody tore off in one pull: it lies curled, white where it is torn, white behind."""
    own = np.random.default_rng(seed)
    ph = own.uniform(0, 6, 6)

    def lie(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = (u - 0.5) * 2 * r * 1.3, (v - 0.5) * 2 * r
        e = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)) * 2
        h = 0.002 + r * 0.30 * np.clip(e - 0.35, 0, 1) ** 1.4 * (1 + 0.8 * np.sin(np.arctan2(v - 0.5, u - 0.5) * 3 + ph[0])) + 0.012 * np.clip(np.sin(u * 7 + ph[1]) * np.sin(v * 6 + ph[2]), 0, 1)
        pull = 1 - 0.32 * np.clip(e - 0.4, 0, 1)
        return np.c_[x * pull + 0.01 * np.sin(v * 19 + ph[3]) * (e > 0.95), y * pull + 0.01 * np.sin(u * 17 + ph[4]) * (e > 0.95), h]

    n = 9
    first = p.count
    p.grid(lie, n, n, "paper", srgb(dye, "paper"))
    v = np.vstack(p.verts[-1:]) if first else p.verts[-1]
    m = np.linalg.inv(p.frames[-1])
    q = v @ m[:3, :3].T + m[:3, 3]
    p.add(q - (0, 0, 0.0006), [(j * (n + 1) + i, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1) for j in range(n) for i in range(n)], "paper", (0.92, 0.9, 0.85, 0), smooth=True)


def hat(p: Mesh, x: float, y: float) -> None:
    """A man's felt hat, upside down on its crown, numbers on slips of paper in it, some drawn and dropped."""
    felt = srgb("#4a3f33", "wool")
    with at(p, (x, y, 0), 30, roll=3):
        prof = [(0.0005, 0.006), (0.045, 0.002), (0.070, 0.006), (0.080, 0.022), (0.084, 0.06), (0.090, 0.103), (0.096, 0.112), (0.120, 0.116), (0.148, 0.121), (0.157, 0.128)]
        inside = [(0.156, 0.1295), (0.147, 0.1235), (0.119, 0.1185), (0.093, 0.1145), (0.087, 0.103), (0.081, 0.06), (0.076, 0.024), (0.066, 0.012), (0.0005, 0.010)]
        with at(p, scale=(1, 1.16, 1)):
            p.lathe([*prof, *inside], "wool", 36, tint=felt)
            p.lathe([(0.0855, 0.072), (0.0905, 0.101), (0.0885, 0.1025)], "cloth_plain", 36, tint=srgb("#1c1a1a", "cloth_plain"))
        own = np.random.default_rng(5)
        for i in range(9):
            with at(p, (float(own.normal(0, 0.03)), float(own.normal(0, 0.035)), 0.02 + 0.005 * i), float(own.uniform(0, 360)), float(own.uniform(-24, 24)), float(own.uniform(-20, 20))):
                slip(p, i)
    for i, (u, v, t) in enumerate(((0.24, -0.08, 20), (0.30, 0.10, 130), (0.10, -0.24, 75))):
        with at(p, (x + u, y + v, 0.0035 + 0.001 * i), t):
            slip(p, i + 11)


def slip(p: Mesh, n: int) -> None:
    """A strip of squared paper folded once, a number on it."""
    from small import write
    for s, t in ((1, 7), (-1, 7)):
        with at(p, roll=-s * t):
            q = [(0, -0.013, 0), (s * 0.026, -0.013, 0), (s * 0.026, 0.013, 0), (0, 0.013, 0)]
            p.poly(q[::s], "paper", (0.95, 0.93, 0.85, 0))
            p.poly(q[::-s], "paper", (0.85, 0.83, 0.76, 0))
    with at(p, (0.012, -0.007, 0.0002), pitch=-90), at(p, roll=0):
        write(p, str(n + 2), 0, 0, 0.012, ink("#23408a"), -0.0022, 0.14, 0.05, middle=True)


def unwrapped(p: Mesh) -> None:
    """The one in hand when everybody went next door: a rubber trout on a board that would sing if one passed it; its paper still under it."""
    torn_paper(p, 0.24, "#b0282c", 8)
    with at(p, (0.0, 0.0, 0.022), 0, pitch=-86):
        o = oblong(-0.17, -0.075, 0.17, 0.075, 0.03, 5)
        loops(p, [np.c_[o[:, 0], np.full(len(o), 0.0), o[:, 1]], np.c_[o[:, 0], np.full(len(o), -0.012), o[:, 1]], np.c_[o[:, 0] * 0.975, np.full(len(o), -0.017), o[:, 1] * 0.95]], "walnut", WALNUT, cap=True)
        s = np.linspace(0, 1, 15)
        x = -0.135 + 0.255 * s
        z = 0.012 * np.sin(s * math.pi) - 0.004
        tall, thick = np.interp(s, (0, 0.06, 0.2, 0.42, 0.7, 0.88, 1), (0.004, 0.015, 0.028, 0.034, 0.022, 0.011, 0.010)), np.interp(s, (0, 0.1, 0.35, 0.8, 1), (0.003, 0.013, 0.019, 0.009, 0.004))
        m = 14
        g = np.arange(m) / m * 2 * math.pi
        rings = [np.c_[np.full(m, a), -0.024 - c * np.cos(g) * 0.8, q + b * np.sin(g)] for a, q, b, c in zip(x, z, tall, thick, strict=True)]
        olive, belly, pink = np.array(srgb("#5c6a3c", "plastic")[:3]), np.array(srgb("#d8d0b4", "plastic")[:3]), np.array(srgb("#c07868", "plastic")[:3])
        up = np.sin(g)
        dye = belly + (olive - belly) * np.clip(up * 1.6 + 0.35, 0, 1)[:, None]
        dye = dye + (pink - dye) * (np.exp(-((up - 0.05) / 0.16) ** 2) * 0.8)[:, None]
        v = np.vstack(rings)
        ink_ = np.c_[np.tile(dye, (len(s), 1)), np.zeros(m * len(s))]
        p.add(v, [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(len(s) - 1) for i in range(m)], "plastic", ink_, smooth=True)
        fin = srgb("#6a7044", "plastic")
        for pts in ([(0.115, 0.008), (0.158, 0.046), (0.150, 0.008), (0.158, -0.036), (0.115, -0.002)], [(-0.01, 0.040), (0.02, 0.064), (0.055, 0.052), (0.05, 0.034)], [(0.0, -0.026), (0.018, -0.05), (0.04, -0.042), (0.03, -0.022)]):
            q = [(a, -0.024, b) for a, b in pts]
            p.poly(q, "plastic", fin)
            p.poly(q[::-1], "plastic", dim(fin, 0.8))
        ball(p, (-0.112, -0.034, 0.006), 0.0048, "glaze", srgb("#c8a838", "glaze"), 10, 6)
        ball(p, (-0.112, -0.0378, 0.006), 0.0026, "glaze", srgb("#0c0c0c", "glaze"), 8, 5)


# --- Paper overhead
def paper_sky(p: Mesh) -> None:
    """The chains are the children's from the house of handprints, brought in a laundry basket every year, longer each time; the crepe is hers. One end has come down and lies on the floor."""
    z = CEIL - 0.03
    chain(p, (1.12, 0.34, z), (6.48, 4.30, z), 0.42, seed=1)
    chain(p, (6.48, 0.34, z), (3.30, 4.02, z), 0.34, seed=2)
    streamer(p, (1.12, 4.30, z), (6.46, 0.30, z), 0.30, "#a8222a", seed=1)
    streamer(p, (1.10, 1.55, z), (6.48, 3.30, z), 0.36, "#1f6a3a", seed=2)
    # The one that came down: from its tack over the hall's opening to the floor
    q = eased(p, [(1.09, 2.90, z), (1.10, 2.93, 1.9), (1.12, 2.98, 1.1), (1.13, 3.02, 0.45), (1.16, 2.98, 0.08), (1.19, 2.86, 0.02), (1.23, 2.72, 0.018), (1.34, 2.60, 0.018)], 6)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = round(run[-1] / 0.052)
    s = np.linspace(0, run[-1], n + 1)
    line = np.stack([np.interp(s, run, q[:, k]) for k in range(3)], -1)
    for i in range(n):
        _link(p, line[i], line[i + 1], i)
    for x, y in ((1.12, 0.34), (6.48, 4.30), (6.48, 0.34), (3.30, 4.02), (1.12, 4.30), (6.46, 0.30), (1.10, 1.55), (6.48, 3.30), (1.09, 2.90)):
        ball(p, (x, y, z + 0.012), 0.0052, "plastic", srgb("#d8d2c0", "plastic"), 8, 5)


def _link(p: Mesh, a: np.ndarray, b: np.ndarray, i: int) -> None:
    """One ring of a chain that hangs straight down or lies."""
    from pathings import CHAIN
    d = b - a
    long = float(np.linalg.norm(d))
    d = d / max(long, 1e-9)
    side = np.cross(d, (0.3, 1.0, 0.2) if abs(d[2]) > 0.7 else (0, 0, 1.0))
    side /= np.linalg.norm(side)
    up = np.cross(side, d)
    roll = (math.pi / 2 if i % 2 else 0) + 0.2 * math.sin(i * 2.7)
    u, w = side * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - side * math.sin(roll)
    r, m = long * 0.78, 8
    t = np.arange(m) / m * 2 * math.pi
    c = (a + b) / 2
    ring = c + np.outer(r * np.cos(t), d) + np.outer(r * 0.72 * np.sin(t), u)
    v = np.vstack([ring - w * 0.0095, ring + w * 0.0095])
    v[:, 2] = np.maximum(v[:, 2], 0.001)
    f = [(j, (j + 1) % m, m + (j + 1) % m, m + j) for j in range(m)]
    dye = srgb(CHAIN[(i * 5 + 2) % 7], "paper")
    both_sides(p, v, f, "paper", dye, 0.72)


BALL = np.array((3.78, 2.08, 2.115))
SPOT = np.array((6.30, 0.42, 2.06))
"""The mirror ball's middle, and the small lamp that is trained on it, clipped to the rod of the drapes."""


def mirror_ball(a: Asset) -> None:
    """Bought in 1978 with green stamps: a ball of mirrors on a chain, over the middle of the floor. A clip lamp shines at it, and every facet lays its speck where a mirror so turned must: on walls, ceiling and floor."""
    p = a.near
    r, rows = 0.118, 10
    silver, grout = srgb("#d4d6da", "chrome"), srgb("#4a4a4c", "plastic")
    box = ((1.05, 6.55), (Y0, 4.40), (0.0, CEIL))
    own = np.random.default_rng(1978)
    v, f, ink_ = [], [], []
    p.lathe([(r * math.cos(t) * 0.985 + 0.0004, r * math.sin(t) * 0.985) for t in np.linspace(-math.pi / 2, math.pi / 2, 13)], "plastic", 20, tuple(BALL), grout)
    spots = []
    for j in range(rows):
        t0, t1 = (-math.pi / 2 + math.pi * (j + e) / rows for e in (0.03, 0.97))
        n = max(5, round(2 * rows * math.cos((t0 + t1) / 2)))
        for i in range(n):
            g0, g1 = (2 * math.pi * (i + e + 0.37 * j) / n for e in (0.03, 0.97))
            tilt = own.normal(0, 0.035, 2)  # set in by hand
            q = np.array([(math.cos(t) * math.cos(g), math.cos(t) * math.sin(g), math.sin(t)) for t, g in ((t0, g0), (t0, g1), (t1, g1), (t1, g0))])
            m = q.mean(0)
            m /= np.linalg.norm(m)
            q = BALL + q * r
            f.append(range(len(v), len(v) + 4))
            v += list(q)
            k = float(own.choice([0.35, 0.62, 0.85, 1.0, 1.12]))
            ink_ += [(silver[0] * k, silver[1] * k, silver[2] * k, 0)] * 4
            e1 = np.cross(m, (0, 0, 1.0)) if abs(m[2]) < 0.98 else np.array((1.0, 0, 0))
            e1 /= np.linalg.norm(e1)
            way = m + e1 * tilt[0] + np.cross(m, e1) * tilt[1]
            way /= np.linalg.norm(way)
            come = BALL + m * r - SPOT
            come /= np.linalg.norm(come)
            if come @ way < -0.12:
                spots.append((BALL + m * r, come - 2 * (come @ way) * way, -(come @ way)))
    p.add(np.array(v), f, "chrome", np.array(ink_))
    p.lathe([(0.0005, r + 0.03), (0.014, r + 0.028), (0.016, r + 0.004), (0.022, r - 0.004)][::-1], "chrome", 14, tuple(BALL), STEEL_C)
    for k in range(9):  # its chain
        z = BALL[2] + r + 0.03 + 0.0205 * k
        if z < CEIL - 0.012:
            t = np.arange(9) / 8 * 2 * math.pi
            c, s = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
            p.tube(np.c_[BALL[0] + 0.0065 * np.cos(t) * c, BALL[1] + 0.0065 * np.cos(t) * s, z + 0.012 + 0.0135 * np.sin(t)], 0.0014, "chrome", 5, STEEL_C, caps=False)
    p.lathe([(0.024, 0.0), (0.022, -0.006), (0.006, -0.014), (0.0005, -0.018)][::-1], "chrome", 16, (BALL[0], BALL[1], CEIL), BRASS)
    SPECKS[:] = []
    more = np.random.default_rng(40)  # some facets are cracked, and throw two or three
    for c, d, much in list(spots):
        for _ in range(2):
            e = d + more.normal(0, 0.24, 3)
            spots.append((c, e / np.linalg.norm(e), much * 0.75))
    for c, d, much in spots:  # each speck a small rounded square, drawn out where the light falls aslant
        far, ax, side = min(((lim - c[k]) / d[k], k, e) for k in range(3) for e, lim in enumerate(box[k]) if d[k] * (1 if e else -1) > 1e-6)
        at_ = c + d * far
        if not 0.5 < far < 6.5 or (ax == 1 and side == 1 and at_[0] > 3.05 and at_[0] < 4.85) or (ax == 1 and side == 0 and 2.4 < at_[0] < 5.5):  # the chimney breast stands before that wall; glass holds no light
            continue
        if (ax == 1 and side == 1 and at_[0] > 5.2) or (ax == 0 and side == 0 and 1.7 < at_[1] < 2.85) or (ax == 0 and side == 1 and at_[1] > 3.35) or (ax != 2 and at_[2] < 0.1):
            continue
        n = np.zeros(3)
        n[ax] = -1.0 if side else 1.0
        u = d - n * (d @ n)
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 0.05 else np.eye(3)[(ax + 1) % 3]
        w = np.cross(n, u)
        slant = min(3.2, 1 / max(abs(d @ n), 0.2))
        SPECKS.append((at_, n, u, w, far, slant, much))
    # The lamp: a tin cup on a spring clip, its flex along the rod and down behind the drape
    way = BALL - SPOT
    from small import aimed
    with aimed(p, tuple(SPOT), tuple(way)):
        p.lathe([(0.0005, -0.075), (0.018, -0.074), (0.021, -0.066), (0.021, -0.028), (0.030, -0.018), (0.046, 0.030), (0.047, 0.032), (0.0445, 0.031), (0.028, -0.016), (0.0005, -0.018)], "enamel", 24, tint=srgb("#2a2a2c", "enamel"))
        p.lathe([(0.0265, -0.012), (0.027, 0.004), (0.018, 0.016), (0.0005, 0.020)], "lit", 18, tint=glow("#ffdca0", 5))
    a.lamp("ceiling", tuple(SPOT + way / np.linalg.norm(way) * 0.05), 0.05, size=0.03, room="living")
    # The page shows a house's `spill` as far as something in it has swung: here the winged key of the lamp's clip, a few degrees, once somebody has been at the door
    x, y, z = SPOT + (0.0, -0.040, 0.075)
    p.box((x - 0.011, y - 0.0015, z - 0.005), (x + 0.011, y + 0.0015, z + 0.005), "chrome", STEEL_C)
    lo, hi = np.array((x - 0.014, y - 0.006, z - 0.007 + FLOOR)), np.array((x + 0.014, y + 0.006, z + 0.007 + FLOOR))
    a.piece("key", tuple(map(float, lo)), tuple(map(float, hi)), "swings", when="been:party", hinge=(float(x), float(y)), turn=8, takes=0.1)


SPECKS: list[tuple] = []
"""Where the ball's mirrors throw their light: place, which way the wall looks, the way the speck is drawn out and across, how far it came, how aslant it falls, how much."""


WARM = (0.019, 0.0125, 0.0068)
"""Their colour, dark, so that what is left of the strength has steps enough to fade in."""


def spill(p: Mesh) -> None:
    """Forty of the specks as light added to what they fall on: soft at the edge, larger and fainter the further they came, drawn out away from the ball."""
    done: list[np.ndarray] = []
    for at_, n, u, w, far, slant, much in sorted(SPECKS, key=lambda q: -q[6] / q[4]):
        if len(done) == 44:
            break
        if any(np.linalg.norm(at_ - q) < 0.42 for q in done):
            continue
        done.append(at_)
        size, long = 0.013 + 0.008 * far, float(np.clip(slant, 1.25, 2.6))
        peak = 0.16 * (0.6 + 0.4 * much) / (1 + 0.16 * far * far)
        t = np.arange(16) / 16 * 2 * math.pi
        square = [np.sign(k) * np.abs(k) ** 0.75 for k in (np.cos(t), np.sin(t))]
        flat_ = np.outer(square[0] * size * long, u) + np.outer(square[1] * size, w)
        c = at_ + n * 0.0022
        v, ink_ = [c], [(*WARM, peak)]
        for k, a in ((0.45, 0.86), (0.75, 0.42), (1.05, 0.12), (1.4, 0.0)):
            v += list(c + flat_ * k)
            ink_ += [(*WARM, peak * a)] * 16
        f = [(0, 1 + i, 1 + (i + 1) % 16) for i in range(16)]
        f += [(1 + 16 * r + i, 17 + 16 * r + i, 17 + 16 * r + (i + 1) % 16, 1 + 16 * r + (i + 1) % 16) for r in range(3) for i in range(16)]
        q = np.array(v)
        if np.cross(q[1] - q[0], q[2] - q[0]) @ n < 0:
            f = [g[::-1] for g in f]
        p.add(q, f, "lit", np.array(ink_), smooth=True)


def drapes(p: Mesh) -> None:
    """Gold, lined, on a brass rod, held back since the first guest: she wants the street to see that they are in."""
    with at(p, (3.95, 0.31, 0), 180):
        for x0, x1, tie, seed in ((-1.80, -1.22, -1.70, 3), (1.22, 1.80, 1.70, 8)):
            drawn_back(p, x0, x1, 0.04, 2.16, srgb("#a8864a", "curtain"), seed=seed, tied=0.95, tie_to=tie, mm=(2.4, 6.0))
        p.tube([(-1.88, 0, 2.175), (1.88, 0, 2.175)], 0.0125, "chrome", 12, BRASS)
        for s in (-1, 1):
            p.lathe(rounded([(0.0005, 0), (0.026, 0.012), (0.03, 0.03), (0.012, 0.05), (0.0005, 0.056)]), "chrome", 16, (s * 1.88, 0, 2.147), BRASS)
            p.tube([(s * 1.84, 0, 2.175), (s * 1.84, 0.13, 2.175)], 0.006, "chrome", 8, BRASS)


def living(a: Asset) -> None:
    p = a.near
    c = Room(a, 5.5, 4.22, CEIL, 23, {"name": "living", "lights": "multi"})
    with on(p, "N", FIRE, 4.40):
        fireplace(c, 1.7, "brick_old", "burning", 4, "landscape", 0.4)
        a.solid_box(-0.93, -0.74, 0.93, 0)
        for i, x in enumerate((-0.74, -0.33, 0.22, 0.36, 0.72)):  # along the mantel, among the candles
            with at(p, (x, -0.41, 1.39), 30 * i):
                glass(p, ("rocks", "sherry", "wine", "rocks", "tall")[i], ("show", "candles", "dinner", "kids", "couple")[i], (0.3, 0.2, 0.6, 0.1, 0.75)[i], ("punch", "sherry", "wine", "cola", "milk")[i], seed=i)
        scatter(p, ((-0.72, -0.60), (-0.60, -0.68), (0.55, -0.66), (0.70, -0.58)), 0.3005, 12)
    with at(p, (*TREE, 0)):
        tree(a, "living", np.random.default_rng(1977), h=2.12, r=0.76, lights="multi", minis=56, c7=26, balls=54, strands=0, tinsel=3, fronds=108, seen=-70, string=60, whole=True, skirt="#1e4a30", rope="paper")
        for x, y, z, much in ((0.2, -0.25, 0.75, 0.035), (0.14, -0.2, 1.25, 0.03), (0.1, -0.1, 1.65, 0.02)):  # so many small bulbs among the boughs light its heart: gathered into three
            a.lamp("figure", (x, y, z), much, (1, 0.45, 0.16), 0.08, "living")
        a.solid_circle((0, 0), 0.46)
    drapes(p)
    stereo(a)
    green_sofa(a)
    rolled_rug(a)
    shoes(p)
    swap(a)
    paper_sky(p)
    mirror_ball(a)
    floor_lamp(a)
    for side, x, y, z, what, w, frame in (("E", 6.55, 1.32, 1.60, "skaters", 0.74, "walnut"), ("E", 6.55, 2.12, 1.66, "cardinal", 0.34, "oak"), ("N", 5.02, 4.40, 1.62, "stitch_wreath", 0.30, "oak")):
        with on(p, side, x, y, z, roll=0.6):
            framed(p, "prints", what, w, None, frame, border=0.035, mount=0.03 if w > 0.5 else 0)
    for x, y, s in ((5.28, 1.02, 7), (1.75, 2.02, 8), (5.42, 2.58, 9)):  # on the floor, by people who sat down where they were
        with at(p, (x, y, 0.001), 40 * s):
            glass(p, "rocks" if s != 8 else "tall", ("icicles", "den", "kids")[s - 7], 0.35, "punch", seed=s)
    napkin(p, 5.36, 1.18, 0.0012, 0.2, "#1f6a3a", 3, 30)
    outlet(p, "W", 1.05, 1.47)
    outlet(p, "N", 2.62, 4.40)
    outlet(p, "S", 5.9, Y0)
    switch(p, "W", 1.05, 2.90, 2, (1, -1))
    register(p, "S", 6.1, Y0, 0.30)
    with on(p, "N", 2.62, 4.40, 0.3):
        q = plugged(p, hue="#17351f")
    flex(p, [q, (2.60, 4.30, 0.06), (2.52, 4.18, 0.006), (2.36, 3.86, 0.006), (2.24, 3.56, 0.10), (2.20, 3.45, 0.30)], "#17351f")
