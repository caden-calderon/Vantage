"""The living room, as the owner of the page loves it, and the entry at its right end. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from borrow import borrow, put
from forms import bend, loops, oblong, raise_
from kit import PLAIN, Asset, Mesh, srgb
from layout import CEIL, ENTRY, FLOOR
from nineties import video_recorder, video_tapes
from prints import covered, framed, hang
from rooms import Room, cards, cottage
from shell import rimmed
from small import (
    RCA,
    WEAVE,
    aimed,
    blob,
    cable,
    carton,
    cup,
    flatly,
    flex,
    folded,
    ink,
    let_go,
    lights_heap,
    pad,
    photo,
    plugged,
    rca,
    smoothed,
    spill,
    split,
    tape,
    write,
    yarn,
)
from things import (
    at,
    ball,
    cookies,
    dim,
    disc,
    glow,
    lamp_table,
    level,
    patch,
    present,
    puff,
    quad,
    rounded,
    slab,
    stocking,
    table,
)
from trees import tree
from walls import BRASS_C, SLATE, TRIM, on
from wear import boot, mitten, parka, scarf, shoe, tubed

PLUM = srgb("#46262a")
CREAM = "#d8cdb0"


def woven(p: Mesh, first: int) -> None:
    """Cloth is knit finer than the palette's, as rooms.furnish has it."""
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


EYES = ((-4.35, 0.25, FLOOR + 0.8, 0.9, 4.25, FLOOR + 1.95), (-1.75, 2.4, FLOOR + 1.2, 3.65, 7.35, FLOOR + 1.9), (-6.0, 3.4, FLOOR + 1.2, -4.4, 4.25, FLOOR + 1.9), (-9.0, -9.0, 1.1, 5.0, 0.0, 2.3))
"""Where eyes may be that see into the living room: in it, in the kitchen and the hall, before the house."""


def unseen(p: Mesh, first: int, lamps: Sequence[dict] = ()) -> None:
    """Leaves out what turns its back on all of them: undersides, what stands against a wall; and what always has something before it."""
    from girl import in_sight, seen_only  # girl.py takes `woven` from here

    # The poles of round things are rings of half a millimetre: drawn together first, or the triangles made of their quads leave slits between them
    v = np.vstack(p.verts)
    for q in p.faces[first:]:
        if len(q) == 4:
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                if np.abs(v[q[a]] - v[q[b]]).max() < 7e-4:
                    v[max(q[a], q[b])] = v[min(q[a], q[b])]
    n = 0
    for i, part in enumerate(p.verts):
        p.verts[i] = v[n : n + len(part)]
        n += len(part)
    seen_only(p, first, *EYES)
    in_sight(p, first, (-4.2, 0.45, FLOOR + 1.0, 0.8, 4.1, FLOOR + 1.85), (-1.7, 4.5, FLOOR + 1.2, 3.55, 7.2, FLOOR + 1.85), (1.2, 0.35, FLOOR + 1.0, 3.6, 4.2, FLOOR + 1.85), (-7.8, 3.5, FLOOR + 1.2, -4.6, 4.15, FLOOR + 1.85), (-7.0, -5.0, 1.2, 4.5, -0.6, 2.2), (-1.4, 7.8, 1.2, 2.6, 11.0, 2.2), lamps=lamps, step=0.62)


def drift(p: Mesh, x: float, y: float, rx: float, ry: float, tall: float, seed: int, n: int = 22) -> None:
    """Snow that blew in and settled: a low heap with an uneven rim, for the page to crumble."""
    rings = ((1.0, 0.0), (0.9, 0.35), (0.7, 0.72), (0.42, 0.94), (0.0, 1.0)) if n > 9 else ((1.0, 0.0), (0.6, 0.8), (0.0, 1.0))
    o = np.array(blob(0, 0, 1, seed, n))
    v = [(x + q[0] * rx * r, y + q[1] * ry * r, 0.003 + tall * h * (1 + 0.18 * math.sin(q[0] * 5 + seed + r * 4))) for r, h in rings[:-1] for q in o] + [(x, y, tall)]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 2) for i in range(n)]
    f += [((len(rings) - 2) * n + i, (len(rings) - 2) * n + (i + 1) % n, len(v) - 1) for i in range(n)]
    first = len(p.faces)
    p.add(np.array(v), f, "snow", smooth=True)
    rimmed(p, first, wide=0.05)


def sole(p: Mesh, x: float, y: float, yaw: float, left: bool, mat: str, tint: tuple, k: float = 1.0) -> None:
    """One wet print of a man's boot, toe toward local +y: what its lugs left, bar by bar, the instep free."""
    s = -1 if left else 1
    at_, in_, out = (-0.134, -0.126, -0.1, -0.05, 0.0, 0.06, 0.1, 0.13, 0.148, 0.157), (-0.006, -0.02, -0.032, -0.031, -0.035, -0.049, -0.047, -0.036, -0.022, -0.008), (0.006, 0.02, 0.033, 0.033, 0.031, 0.046, 0.045, 0.036, 0.022, 0.006)
    u = np.linspace(-1, 1, 6)
    with at(p, (x, y, 0), yaw, scale=(s * k, k, 1)):
        for i, a in enumerate(np.arange(-0.131, 0.15, 0.0148)):
            if -0.058 < a < -0.018:
                continue
            rows = []
            for e, way in ((a, 1), (a + 0.0098, -1)):
                m = e + 0.007 * (1 - u**2) * (1 if a > -0.03 else -1)
                lo, hi = np.interp(m, at_, in_), np.interp(m, at_, out)
                rows += [(float(l + (h - l) * (q + 1) / 2), float(b), 0.0045) for l, h, q, b in list(zip(lo, hi, u, m))[::way]]
            p.poly(rows, mat, dim(tint, 1 + 0.09 * math.sin(i * 2.3)))


def door_wreath(a: Asset, rng: np.random.Generator, r: float, out: float) -> None:
    """trees.wreath for a door with a pane in it, which that one takes for a wall: the end of its string goes over the moulding round the glass, flat along the leaf and in by the hinges, `out` to the right of the middle."""
    import wreaths
    from trees import LIGHTS  # its import has put tools/houses on the path

    p = a.near
    own = np.random.default_rng(int(rng.uniform(0, 1, max(12, int(r * 105)) * 15)[0] * 2**31))
    thick = 0.2 * r + 0.004
    start = -math.pi / 2 + 0.88
    turns = [start + 2 * math.pi * (i + 0.5 + float(own.uniform(-0.25, 0.25))) / 12 for i in range(12)]
    glass_ = LIGHTS["warm"]
    end = wreaths.ring(p, r, thick, own, turns, lambda i, q, way: a.bulb("mini", str(glass_[i % len(glass_)]), q, way, string=71, clear=True), start=start, bowed=True, cones=2)
    wreaths.lead(p, lambda x, z: -0.009 if abs(x) < 0.225 else 0.012, end, out - float(end[0]), 0.012, 1)
    wreaths.bow(p, (0, -2.25 * thick, -r * 0.95), 0.46 * r, srgb("#a81418", "cloth_plain"), rng=own)


def front_leaf(a: Asset, rng: np.random.Generator) -> None:
    """The front door, wide open, its wreath toward whoever comes in; the keys still in it."""
    p = a.near
    w, h, t = 0.885, 2.02, 0.022
    with at(p, (0.44, 0.185, 0), 71):  # as far as the wall lets it: nobody brushes the wreath
        a.solid_box(0, -0.03, w, 0.03)
        n, cx, cz, rx, rz = 48, w / 2, 1.2, 0.2, 0.5
        an = (np.arange(n) + 0.5) / n * 2 * math.pi
        oval = np.c_[cx + rx * np.cos(an), cz + rz * np.sin(an)]
        out = []
        for c, s in zip(np.cos(an), np.sin(an)):  # where a ray from the middle meets the edge of the leaf
            k = min((w / 2) / max(abs(c), 1e-9), ((h - cz) if s > 0 else (cz - 0.012)) / max(abs(s), 1e-9))
            out.append((cx + c * k, cz + s * k))
        corners = [(w, h), (0, h), (0, 0.012), (w, 0.012)]
        for side, paint in ((-1, ("trim", TRIM)), (1, ("paint", PLUM))):  # inside cream, outside plum
            y = side * t
            v = [(x, y, z) for x, z in oval] + [(x, y, z) for x, z in out] + [(x, y, z) for x, z in corners]
            f = []
            for i in range(n):
                j = (i + 1) % n
                quad_ = [i, n + i, n + j, j]
                for k, (x, z) in enumerate(corners):
                    a0, a1 = out[i], out[j]
                    if (abs(a0[0] - x) < 1e-6) != (abs(a1[0] - x) < 1e-6) and (abs(a0[1] - z) < 1e-6) != (abs(a1[1] - z) < 1e-6) and (abs(a0[0] - x) < 1e-6 or abs(a0[1] - z) < 1e-6) and (abs(a1[0] - x) < 1e-6 or abs(a1[1] - z) < 1e-6):
                        quad_ = [i, n + i, 2 * n + k, n + j, j]
                f.append(quad_ if side < 0 else quad_[::-1])
            p.add(np.array(v), f, *paint)
            ring = np.vstack([np.c_[cx + (rx + 0.012) * np.cos(an), np.full(n, y * 1.25), cz + (rz + 0.012) * np.sin(an)]])
            p.tube(np.vstack([ring, ring[:1]]), 0.014, paint[0], 6, paint[1], caps=False)
        p.box((0, -t, 0.012), (w, t, h), "trim", TRIM, skip="fk")
        # Leaded glass in it, clouded so that the parcel boy sees nothing.
        p.poly([(x, -0.002, z) for x, z in oval], "curtain", (0.3, 0.3, 0.27, 0))
        p.poly([(x, 0.002, z) for x, z in oval[::-1]], "curtain", (0.3, 0.3, 0.27, 0))
        lead = srgb("#6a5a38", "metal")
        for k in range(8):
            cc, ss = math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)
            p.tube([(cx + cc * rx * 0.55, 0, cz + ss * rz * 0.55), (cx + cc * rx, 0, cz + ss * rz)], 0.004, "metal", 4, lead, caps=False)
        for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            p.tube([(cx + sx * rx * 0.55, 0, cz), (cx, 0, cz + sz * rz * 0.55)], 0.004, "metal", 4, lead, caps=False)
            p.poly([(cx, -0.004, cz + sz * rz * 0.18), (cx + sx * rx * 0.18, -0.004, cz), (cx, -0.004, cz)][:: sx * sz], "curtain", srgb("#a83a34", "curtain"))
        ring = [(cx + rx * 0.55 * math.cos(q), 0, cz + rz * 0.55 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 37)]
        p.tube(ring, 0.005, "metal", 4, lead, caps=False)
        p.box((0.05, t, 0.03), (w - 0.05, t + 0.003, 0.2), "metal", (*srgb("#a58a5a", "metal")[:3], 0.3), skip="f")
        for s in (-1, 1):
            for z, prof in ((0.93, [(0.034, 0), (0.0335, 0.003), (0.03, 0.0065), (0.014, 0.0095), (0.0115, 0.014), (0.0115, 0.03), (0.016, 0.0345), (0.0255, 0.0395), (0.0295, 0.0475), (0.0285, 0.056), (0.021, 0.0625), (0.01, 0.065), (0.0005, 0.0655)]),
                            (1.1, [(0.0315, 0), (0.031, 0.005), (0.0285, 0.0125), (0.024, 0.0155), (0.0135, 0.016), (0.013, 0.0185), (0.0005, 0.019)])):
                with at(p, (w - 0.07, s * t, z), pitch=90 if s < 0 else -90):
                    p.lathe(prof, "chrome", 18, tint=BRASS_C)
        with at(p, (w - 0.07, t + 0.019, 1.1)):  # the bunch of keys, one of them in the lock
            bow, house, car = smoothed([(-0.011, -0.004), (0.011, -0.004), (0.0125, 0.008), (0.006, 0.017), (-0.006, 0.017), (-0.0125, 0.008)], 2), srgb("#b08a40", "chrome"), (0.42, 0.42, 0.43, 0)

            def key(tint: tuple, long: float = 0.034) -> None:
                """Head at the origin, its hole a little over it, the blade down with the cuts of its teeth."""
                teeth = [(-0.0042, -0.004), (-0.0042, -long), (-0.001, -long - 0.004), (0.0022, -long + 0.001)]
                for k in range(5):
                    q = -long + 0.0045 + 0.005 * k
                    teeth += [(0.0022 + 0.0024 * (k * 3 % 5 != 1), q), (0.0012, q + 0.0025)]
                slab(p, [*teeth, (0.0044, -0.007), (0.0044, -0.004)], 0.002, "chrome", tint, True)
                with at(p, (0, -0.0004, 0)):
                    slab(p, [tuple(c) for c in bow], 0.0028, "chrome", dim(tint, 1.05), True)
                    p.poly([(0.0033 * math.cos(q), -0.0003, 0.0095 + 0.0033 * math.sin(q)) for q in np.arange(10) * math.pi / 5], "plastic", (0.03, 0.025, 0.02, 0))
            with at(p, (0, 0.0045, 0), pitch=-90), at(p, (0, 0, 0), 90):  # in it to its shoulder
                key(house)
            ring = [(0.0128 * math.sin(q), 0.0315 + 0.002 * math.sin(q), -0.0125 + 0.0135 * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 21)]
            p.tube(ring, 0.0011, "chrome", 5, (0.5, 0.5, 0.51, 0), caps=False)
            for k, (lean, tint, long) in enumerate(((17, car, 0.04), (-8, house, 0.032))):
                with at(p, (0, 0.0318 + 0.0034 * k, -0.0245), 180, roll=lean), at(p, (0, 0, -0.0095)):
                    key(tint, long)
            with at(p, (0.001, 0.0385, -0.026), roll=3):  # a tag of plastic, its edges gone round
                pad(p, (-0.0115, 0, -0.055), (0.0115, 0.0034, 0.004), 0.0016, "plastic", srgb("#a02020", "plastic"), k=1)
        cable(p, [(w - 0.03, -t - 0.008, 1.42), (w - 0.035, -t - 0.012, 1.32), (w - 0.03, -t - 0.01, 1.24)], 0.004, BRASS_C, 3, mat="chrome")
        with at(p, (cx, t + 0.012, 1.5), 180):
            door_wreath(a, rng, 0.17, w / 2)


def entry(a: Asset) -> None:
    p, rng, first = a.near, np.random.default_rng(51), len(a.near.faces)
    x0, y0, x1, y1 = ENTRY
    # Slate, laid in 1965 by somebody with an eye for it.
    level(p, x0, y0, x1, y1, 0.0, "concrete", srgb("#57524a", "concrete"))
    nx, ny = 5, 5
    gx, gy = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), indexing="ij")
    j = rng.uniform(-0.055, 0.055, (nx + 1, ny + 1, 2))
    j[[0, -1], :, 0] = 0
    j[:, [0, -1], 1] = 0
    gx, gy = x0 + (x1 - x0) * (gx + j[..., 0]), y0 + (y1 - y0) * (gy + j[..., 1])
    for i in range(nx):
        for k in range(ny):
            q = np.array([(gx[i + a_, k + b_], gy[i + a_, k + b_]) for a_, b_ in ((0, 0), (1, 0), (1, 1), (0, 1))])
            mid = q.mean(0)
            q = mid + (q - mid) * (1 - 0.013 / np.linalg.norm(q - mid, axis=1, keepdims=True))
            p.poly([(*v, 0.0035) for v in q], "concrete", dim(srgb(SLATE[int(rng.integers(4))], "concrete"), float(rng.uniform(0.75, 1.15))))
    p.box((x0 - 0.012, y0, 0), (x0 + 0.012, y1 + 0.012, 0.008), "metal", srgb("#a58a5a", "metal"), skip="b")
    p.box((x0, y1 - 0.012, 0), (x1, y1 + 0.012, 0.008), "metal", srgb("#a58a5a", "metal"), skip="b")
    front_leaf(a, rng)
    # The mat, kicked askew, and what the wind brought
    with at(p, (0.0, 0.53, 0.004), 5):
        p.bevel_box((-0.38, -0.23, 0), (0.38, 0.23, 0.016), 0.006, "wool", srgb("#5a4028", "wool"))
        with flatly(p, 0, 0, 0.0165):
            write(p, "WELCOME", 0, -0.02, 0.085, srgb("#2a1c12", "wool"), pen=0.2, mat="wool", middle=True)
    drift(p, -0.09, 0.30, 0.34, 0.2, 0.062, 3, 40)
    drift(p, 0.17, 0.42, 0.2, 0.15, 0.036, 8, 34)
    drift(p, -0.30, 0.55, 0.12, 0.11, 0.022, 5, 28)
    for _ in range(9):  # lumps off a boot
        x, y = float(rng.uniform(-0.45, 0.35)), float(rng.uniform(0.6, 1.25))
        drift(p, x, y, 0.018, 0.015, 0.012, int(rng.integers(99)), 9)
    wet = (0.085, 0.08, 0.078, 0)
    for x, y, r, s in ((-0.12, 0.92, 0.15, 2), (0.22, 0.74, 0.1, 5), (-0.4, 0.78, 0.075, 9), (0.05, 1.3, 0.06, 4), (-0.26, 1.18, 0.035, 7)):
        spill(p, blob(x, y, r, s, 48 if r > 0.05 else 28), 0.0042, "plastic", wet)
        spill(p, blob(x, y, r * 1.13, s, 48 if r > 0.05 else 28), 0.0039, "linoleum", (0.2, 0.185, 0.17, 0))  # where it has begun to dry
    # In he came, five steps, each fainter, and there they end.
    soak = (0.075, 0.052, 0.036, 0)
    for i, (x, y, yaw, left) in enumerate(((-0.05, 1.12, 4, False), (-0.19, 1.45, 8, True), (-0.10, 1.95, 14, False), (-0.33, 2.3, 22, True), (-0.36, 2.72, 30, False))):
        stone = y < y1
        sole(p, x, y, yaw, left, "linoleum" if stone else "carpet", (0.16, 0.15, 0.14, 0) if stone else dim(soak, 1 + 0.25 * (i - 2)))
    # Pegs: hers, the baby's, a scarf; his and her mother's are bare.
    with on(p, "E", 0.95, 1.36, 1.62):
        p.bevel_box((-0.34, -0.02, -0.045), (0.34, 0, 0.045), 0.006, "oak", (0.42, 0.42, 0.46, 0))
        for k in range(5):
            x = -0.28 + 0.14 * k
            with aimed(p, (x, -0.017, -0.001), (0, -1, 0.16)):  # turned, a round head to it
                p.lathe(rounded([(0.0105, 0), (0.0085, 0.004), (0.0068, 0.014), (0.0066, 0.034), (0.0098, 0.042), (0.0122, 0.050), (0.0098, 0.0575), (0.0004, 0.060)], 2), "oak", 16, tint=(0.42, 0.40, 0.42, 0))
        with at(p, (-0.28, -0.045, 0.012)):
            ends = parka(p, srgb("#8a2a50", "cloth_plain"), 0.72, 0.36, 2, srgb("#3a2a4a", "cloth_plain"), (0.78, 0.74, 0.66, 0), 8)
            for e, s in zip(ends, (-1, 1)):  # mittens on a string through her sleeves
                p.tube([e + (0, 0, 0.02), e + (0.004 * s, -0.004, -0.02), e + (0.002, -0.006, -0.055)], 0.0017, "wool", 4, srgb("#d8cdb0", "wool"), caps=False)
                with at(p, e + (0.002, -0.006, -0.052), 14 * s, scale=(s, 1, 1)):
                    mitten(p, srgb("#d8cdb0", "wool"), 0.86, srgb("#8a2a50", "wool"))
        with at(p, (0.28, -0.045, 0.012)):
            parka(p, srgb("#5a86a8", "cloth_plain"), 0.4, 0.25, 5, srgb("#b8a878", "cloth_plain"), None, 6)
        with at(p, (0.0, -0.012, 0.016)):  # a long scarf over its peg
            scarf(p, (srgb("#1e4a30", "wool"), srgb("#c8bca0", "wool"), srgb("#8c1a1c", "wool")), (0.68, 0.86), 0.16, 3)
    # A rubber tray, small boots that dripped into it, and his other shoes
    with on(p, "E", 0.95, 1.45, 0.004):
        p.box((-0.33, -0.36, 0), (0.33, -0.02, 0.006), "rubber", skip="b")
        for x0, y0, x1, y1 in ((-0.33, -0.36, 0.33, -0.35), (-0.33, -0.03, 0.33, -0.02), (-0.33, -0.35, -0.32, -0.03), (0.32, -0.35, 0.33, -0.03)):  # its rim, and the ribs they stand on
            p.box((x0, y0, 0.006), (x1, y1, 0.018), "rubber", skip="b")
        for i in range(11):
            p.box((-0.3 + 0.0585 * i, -0.34, 0.006), (-0.285 + 0.0585 * i, -0.04, 0.0125), "rubber", skip="b")
        for k, (x, yaw, scale, tall, hue) in enumerate(((-0.255, 12, 0.72, 0.27, "#8a2a50"), (-0.145, -4, 0.72, 0.262, "#8a2a50"), (-0.035, 5, 0.46, 0.155, "#c8a030"), (0.04, 24, 0.46, 0.15, "#c8a030"))):
            with at(p, (x, -0.19 + 0.03 * (scale < 0.5), 0.0125), yaw):
                boot(p, srgb(hue, "plastic"), tall, scale, k % 2 == 0, lean=0.012 * (-1) ** k)
        for x, yaw in ((0.155, 8), (0.262, -3)):
            with at(p, (x, -0.185, 0.0125), yaw):
                shoe(p, srgb("#4a2f1c", "plastic"), yaw > 0)
        spill(p, blob(-0.19, -0.2, 0.06, 3, 30), 0.0128, "plastic", (0.05, 0.05, 0.055, 0))
    # The narrow table where everything lands. The coffee has a skin on it.
    a.solid_box(0.66, 1.78, 0.95, 2.28)
    a.solid_box(0.64, 1.1, 0.95, 1.76, 0.4)
    with on(p, "E", 0.95, 2.02):
        with at(p, (0, -0.15, 0)):
            table(p, 0.5, 0.27, 0.76, "walnut", (0.8, 0.7, 0.62, 0), shelf=True, over=0.025)
        with at(p, (0, 0, 1.45), roll=-0.8):  # a glass gone brown at its corners
            glass(p, 0.36, 0.5)
        with at(p, (0.17, -0.19, 0.76), 200):
            z = cup(p, srgb("#c9b48c", "trim"), inside="#241509", full=0.6)
            for r, k in ((0.021, 4), (0.009, 7)):
                p.poly([(q[0], q[1], z + 0.0006 + 0.0002 * (k > 4)) for q in blob(0.008 - 0.02 * (k > 4), 0.004, r, k, 20)], "paint", srgb("#5a4028" if k < 5 else "#6a4c30"))
        with at(p, (0.04, -0.2, 0.76), 12):  # the tester for old bulbs: a grey box, a well to screw them into, a lamp that says yes
            grey = srgb("#8a8a80", "plastic")
            pad(p, (-0.05, -0.03, 0), (0.05, 0.03, 0.036), 0.0065, "plastic", grey, n=2, skip="b")
            p.lathe([(0.0165, 0.0355), (0.0165, 0.0415), (0.0155, 0.043), (0.0135, 0.043), (0.0125, 0.0415), (0.0125, 0.037), (0.0004, 0.037)], "chrome", 20, (-0.022, 0.004, 0), srgb("#b08a40", "chrome"))
            with at(p, (0.03, 0.006, 0.0358)):
                p.lathe([(0.0088, 0), (0.0084, 0.003), (0.0066, 0.0036)], "chrome", 18, tint=(0.45, 0.45, 0.45, 0))
                p.lathe([(0.0066, 0.0032), (0.0064, 0.007), (0.0042, 0.0098), (0.0004, 0.0106)], "lit", 14, tint=glow("#ff8020", 2.2))
            quad(p, -0.036, 0.009, 0.036, 0.027, "paper", ink("#c8503c"), -0.0304)
            write(p, "GOOD", -0.0315, 0.0135, 0.009, ink("#e0d6b8"), -0.0308, 0.17)
            write(p, "BAD", 0.012, 0.0135, 0.009, ink("#2a1c14"), -0.0308, 0.17)
            for sx in (-1, 1):  # the screws that hold its lid
                p.lathe([(0.0028, 0.0357), (0.0024, 0.0368), (0.0003, 0.037)], "chrome", 10, (sx * 0.042, 0.021, 0))
            end = cable(p, [(0.049, 0.002, 0.014), (0.063, 0.005, 0.009), (0.098, 0.03, 0.002), (0.1, 0.075, 0.002), (0.06, 0.09, 0.002), (0.034, 0.066, 0.006)], 0.002, srgb("#1a1a1a", "plastic"), 6, 6, floor=0)
            with aimed(p, (*end[-1][:2], 0.0072), (*(end[-1] - end[-2])[:2], 0)):  # and its plug
                p.lathe([(0.0024, 0), (0.0042, 0.004), (0.0064, 0.0055), (0.007, 0.013), (0.007, 0.022), (0.0004, 0.0225)], "plastic", 14, tint=srgb("#1a1a1a", "plastic"))
                for s in (-1, 1):
                    p.box((s * 0.0038 - 0.0005, -0.0024, 0.0222), (s * 0.0038 + 0.0005, 0.0024, 0.036), "chrome", srgb("#b08a40", "chrome"), skip="b")
        with at(p, (-0.13, -0.15, 0.76), -14):  # a carton of spares, each in its cell; two cells are bare
            carton(p, 0.17, 0.12, 0.06, ink("#a8322c"), 0.052, ink("#c8b88c"), (125, 100, 95, 130))
            board = ink("#b8a878")
            for x in (-0.0415, 0.0, 0.0415):
                for s in (-1, 1):
                    p.poly([(x + s * 0.0006, -0.056, 0.008), (x + s * 0.0006, 0.056, 0.008), (x + s * 0.0006, 0.056, 0.05), (x + s * 0.0006, -0.056, 0.05)][::s], "paper", dim(board, 0.9))
            for s in (-1, 1):
                p.poly([(-0.081, s * 0.0006, 0.008), (0.081, s * 0.0006, 0.008), (0.081, s * 0.0006, 0.05), (-0.081, s * 0.0006, 0.05)][::-s], "paper", board)
            for i, (n, hue) in enumerate(((0, "#a81414"), (1, "#1c3a8a"), (2, "#1c6a2c"), (4, "#c06010"), (6, "#a81414"), (7, "#c89018"))):
                with at(p, (-0.062 + 0.0415 * (n % 4) + 0.003 * math.sin(i * 2), -0.028 + 0.056 * (n // 4) + 0.003 * math.cos(i * 3), 0.0085), pitch=5 * math.sin(i * 2.1), roll=6 * math.cos(i * 1.7)):
                    p.lathe([(0.003, 0), (0.0065, 0.002), (0.0085, 0.005), (0.0076, 0.008), (0.0085, 0.011), (0.0076, 0.014), (0.0085, 0.017), (0.0085, 0.0215)], "chrome", 14, tint=srgb("#b08a40", "chrome"))
                    p.lathe([(0.0086, 0.021), (0.0108, 0.0245), (0.0142, 0.033), (0.0148, 0.04), (0.0132, 0.05), (0.0092, 0.0605), (0.0045, 0.0685), (0.0004, 0.0715)], "plastic", 16, tint=srgb(hue, "plastic"))
        with at(p, (0, -0.14, 0.166)):
            folded(p, 0.2, 0.16, 0.05, srgb("#8a6a3a", "wool"), "wool", 2)
        for i in range(4):  # the post
            with at(p, (0.2 - 0.004 * i, -0.09, 0.762 + 0.0025 * i), 8 * i - 14):
                level(p, -0.055, -0.035, 0.055, 0.035, 0, "paper", ink(("#e0d8c4", "#c8d0d8", "#e8e2d0", "#a83a34")[i]))
    a.solid_box(1.0, 3.5, 1.7, 4.3)  # their coats of all winters, behind a door that is shut
    # He was looking for the dead one. Half of them burn, on the floor, where he put them down.
    lights_heap(a, rng, [(0.93, 1.78, 0.3), (0.86, 1.8, 0.03), (0.6, 1.92, 0.012), (0.5, 2.1, 0.012), (0.62, 2.24, 0.03), (0.74, 2.08, 0.04), (0.6, 1.98, 0.05), (0.46, 2.0, 0.03), (0.42, 2.2, 0.012), (0.56, 2.34, 0.012), (0.7, 2.2, 0.05), (0.66, 2.02, 0.06), (0.52, 2.1, 0.06),
                         (0.5, 2.26, 0.05), (0.62, 2.12, 0.07), (0.72, 1.95, 0.05)], 0.15, (0, 0.55), 40, floor=0)
    with on(p, "E", 0.95, 1.80, 0.3):
        p.box((-0.018, -0.035, -0.008), (0.018, -0.006, 0.03), "plastic", srgb("#12301c", "plastic"), skip="k")
    woven(p, first)
    unseen(p, first, a.lamps)


def glass(p: Mesh, w: float, h: float) -> None:
    """A mirror in a moulded frame, middle at the origin."""
    b = 0.035
    for x0, z0, x1, z1 in ((-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
        p.bevel_box((x0, -0.026, z0), (x1, 0, z1), 0.007, "walnut", (0.9, 0.8, 0.7, 0))
    a, c = w / 2 - b, h / 2 - b
    v = np.array([(-a, -0.008, -c), (a, -0.008, -c), (a, -0.008, c), (-a, -0.008, c), (0, -0.008, 0)])
    dark, clear = (0.16, 0.13, 0.09, 0), (0.42, 0.42, 0.41, 0)
    p.add(v, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], "metal", np.array([dark, dark, dark, dark, clear]))


def recliner(p: Mesh, t: tuple = srgb("#5c4330", "cloth_plain")) -> range:
    """His: three fat pillows for a back, a panel for the feet that has stopped closing all the way, arms rubbed pale. Front toward -y. Gives its faces, for what is thrown over it."""
    mat, first = "cloth_plain", len(p.faces)
    dark, pale = dim(t, 0.62), dim(t, 1.16)
    p.box((-0.33, -0.3, 0.02), (0.33, 0.34, 0.12), "paint", (0.05, 0.04, 0.035, 0), skip="tb")  # the frame it rocks on
    for s in (-1, 1):
        a, b = sorted((s * 0.27, s * 0.41))
        pad(p, (a, -0.4, 0.07), (b, 0.36, 0.53), 0.04, mat, t, 0.008, 1, "b", 0.004, 3 + s, 0.3)
        a, b = sorted((s * 0.262, s * 0.438))  # the pad on it, sewn on, flattened where his elbow lies
        pad(p, (a, -0.43, 0.5), (b, 0.3, 0.638), 0.066, mat, pale, 0.009, 3, "", 0.007, 8 + s, tuck=0.005)
        q = np.linspace(-1, 1, 13)  # the cord sewn round the front of it, under the pad
        p.tube(np.c_[s * 0.35 + 0.079 * q, -0.4 - 0.012 * (1 - np.abs(q) ** 4), 0.507 + 0.022 * np.abs(q) ** 5], 0.0042, mat, 6, dark, caps=False)
    pad(p, (-0.264, -0.385, 0.27), (0.264, 0.2, 0.478), 0.085, mat, dim(t, 1.06), 0.03, 3, "bk", 0.01, 2, tuck=0.004)
    with at(p, (0, -0.375, 0.13), pitch=5):  # the footrest, two rolls and the seam between
        pad(p, (-0.257, -0.07, 0.0), (0.257, 0.0, 0.128), 0.055, mat, t, 0.01, 2, "k", 0.004, 5, tuck=0.004)
        pad(p, (-0.257, -0.074, 0.12), (0.257, 0.0, 0.268), 0.06, mat, dim(t, 1.05), 0.012, 2, "k", 0.004, 6, tuck=0.004)
    with at(p, (0, 0.17, 0.42), pitch=-15):
        # What they are sewn to: between the arms below, as wide as the whole chair over them
        pad(p, (-0.258, 0.02, -0.2), (0.258, 0.2, 0.27), 0.06, mat, dim(t, 0.8), 0.0, 1, "kt", shade=0.3, seed=9)
        pad(p, (-0.342, 0.01, 0.226), (0.342, 0.2, 0.668), 0.092, mat, dim(t, 0.88), 0.012, 2, seed=9, k=3)
        for half, z0, z1, y0, plump, seed in ((0.262, -0.03, 0.238, -0.105, 0.022, 11), (0.33, 0.228, 0.448, -0.092, 0.024, 12), (0.334, 0.436, 0.69, -0.1, 0.028, 13)):
            pad(p, (-half, y0, z0), (half, 0.1, z1), 0.074, mat, dim(t, (1.02, 1.0, 1.08)[seed - 11]), plump, (14, 1, 2), "k", 0.008, seed, k=3, tuck=0.013)
    # The lever, of oak, polished by one hand
    with at(p, (-0.418, -0.12, 0.31), scale=(-1, 1, 1)):
        p.tube(bend([(-0.01, 0, 0), (0.022, 0, 0), (0.034, -0.02, 0.006), (0.034, -0.09, 0.022), (0.034, -0.16, 0.034), (0.034, -0.185, 0.036)], 3), np.interp(np.arange(16), (0, 5, 9, 12, 14, 15), (0.009, 0.0105, 0.0105, 0.0142, 0.012, 0.004)), "oak", 14, (0.42, 0.32, 0.24, 0))
    return range(first, len(p.faces))


def cardigan(p: Mesh, onto: range) -> None:
    """Her father's, let fall over the arm: knitted, bunched where it was dropped and in folds down the outside, a band of ribs along its edge, one sleeve flung over it."""
    t, rib = srgb("#3f6650", "wool"), srgb("#2f4c3c", "wool")
    path = np.array([(0.0, 0.565), (0.1, 0.56), (0.2, 0.62), (0.25, 0.68), (0.31, 0.7), (0.39, 0.7), (0.45, 0.66), (0.475, 0.55), (0.485, 0.33)])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q = v * run[-1]
        x, z = np.interp(q, run, path[:, 0]), np.interp(q, run, path[:, 1])
        dx, dz = np.interp(q + 0.03, run, path[:, 0]) - np.interp(q - 0.03, run, path[:, 0]), np.interp(q + 0.03, run, path[:, 1]) - np.interp(q - 0.03, run, path[:, 1])
        long = np.maximum(np.hypot(dx, dz), 1e-6)
        fold = (0.012 + 0.012 * v) * (1 + np.sin(2 * math.pi * (3.4 * u + 0.12 * np.sin(4 * v + 1)) + 0.7))  # off the arm, in three folds and a half
        return np.c_[x - dz / long * fold, 0.085 - 0.36 * u * (0.86 + 0.26 * v) + 0.03 * v, z + dx / long * fold]
    nu, nv = 24, 20
    # Knitted in ribs from hem to neck, bands along its edges
    x = let_go(p, start, nu, nv, "wool", lambda i, j: rib if j == nv - 1 or i >= nu - 2 else dim(t, 0.93 + 0.1 * (i % 2)), edge=rib, onto=onto, thick=0.01, stiff=0.1, slack=1.03, seconds=1.1, rub=0.96, seed=6)

    def over(j: float, i: float, off: float) -> np.ndarray:
        """A point off the cloth, at row j and column i of it."""
        a, b = min(int(j), nv - 1), min(int(i), nu - 1)
        u, v = i - b, j - a
        here = x[a, b] * (1 - u) * (1 - v) + x[a, b + 1] * u * (1 - v) + x[a + 1, b] * (1 - u) * v + x[a + 1, b + 1] * u * v
        n = np.cross(x[a, b + 1] - x[a, b], x[a + 1, b] - x[a, b])
        return here + n / np.linalg.norm(n) * off
    # One sleeve flung across it, flat as an empty sleeve is, creased at the elbow, its cuff below the hem
    way = [over(j, i * nu / 13, 0.0135) for j, i in ((5.0, 9.6), (7.2, 9.0), (9.5, 8.2), (11.8, 7.2), (14.0, 6.0), (16.2, 5.2), (18.4, 5.0))]
    size = [(0.011, 0.074), (0.0125, 0.07), (0.013, 0.064), (0.0125, 0.058), (0.0135, 0.055), (0.013, 0.05), (0.012, 0.045)]
    tubed(p, way, size, "wool", dim(t, 0.98), 16, 3, 0.07, 3, 0.16)
    end, along = way[-1], (way[-1] - way[-2]) / np.linalg.norm(way[-1] - way[-2])
    tubed(p, [end - along * 0.012, end + along * 0.004, end + along * 0.03, end + along * 0.056, end + along * 0.06], [(0.012, 0.043), (0.0125, 0.039), (0.0118, 0.037), (0.0125, 0.039), (0.004, 0.034)], "wool", rib, 16, 1, 0.0, 0, 0.25)
    tubed(p, [way[0] + (way[0] - way[1]) * 0.1, way[0], way[0] + (way[1] - way[0]) * 0.12], [(0.002, 0.066), (0.0115, 0.075), (0.0112, 0.0735)], "wool", rib, 16, 1)  # the seam it is sewn in by
    for k in range(4):  # buttons of leather down the band
        c = over(4.5 + 4 * k, nu - 1.0, 0.006)
        n = over(4.5 + 4 * k, nu - 1.0, 1.0) - over(4.5 + 4 * k, nu - 1.0, 0.0)
        with aimed(p, c, n):
            p.lathe([(0.0088, -0.002), (0.0096, 0.0006), (0.009, 0.0026), (0.0062, 0.0036), (0.0004, 0.0032)], "plastic", 14, tint=srgb("#3a2414", "plastic"))


def tube_set(a: Asset, w: float, room: str, much: float) -> list[list[float]]:
    """The television: a big tube in a grey case, 1991, drawn in toward its back. Its picture is one flat rectangle, laid 0 to 1 across and up, for the page to draw on. Gives its corners in the asset's axes."""
    p = a.near
    h, d = w * 0.82, w * 0.74
    dark, face = srgb("#2c2c30", "plastic"), srgb("#161618", "plastic")
    sw, sh = w * 0.8, w * 0.6
    cz = h - 0.038 - sh / 2
    x0, x1, z0, z1 = -sw / 2, sw / 2, cz - sh / 2, cz + sh / 2
    ring = lambda y, a_, b_, c_, d_, r, n=4: np.array([(x, y, z) for x, z in oblong(a_, b_, c_, d_, r, n)])
    e = w / 2
    # From behind to the front: the neck of the tube, the shoulder, the case, its rolled edge; then in over the bezel to the glass
    back = [ring(d, -e * 0.5, 0.09, e * 0.5, h * 0.7, 0.03), ring(d - 0.012, -e * 0.54, 0.075, e * 0.54, h * 0.73, 0.03), ring(d * 0.66, -e * 0.62, 0.05, e * 0.62, h * 0.8, 0.04), ring(d * 0.42, -e * 0.95, 0.014, e * 0.95, h * 0.975, 0.03),
            ring(d * 0.385, -e, 0.008, e, h, 0.022)]
    loops(p, back, "plastic", [dim(dark, 0.85), dark, dark, dark, dark], first=True)
    loops(p, [back[-1], ring(0.012, -e, 0.008, e, h, 0.022), ring(0.003, -e + 0.003, 0.011, e - 0.003, h - 0.003, 0.02), ring(0.0, -e + 0.011, 0.019, e - 0.011, h - 0.011, 0.016)], "plastic", dark)
    lip = [ring(0.0, -e + 0.011, 0.019, e - 0.011, h - 0.011, 0.016), ring(0.0, x0 - 0.016, z0 - 0.016, x1 + 0.016, z1 + 0.016, 0.034), ring(0.006, x0 - 0.01, z0 - 0.01, x1 + 0.01, z1 + 0.01, 0.032), ring(0.0205, x0 + 0.002, z0 + 0.002, x1 - 0.002, z1 - 0.002, 0.026)]
    loops(p, lip[:2], "plastic", dark, smooth=False)
    loops(p, lip[1:], "plastic", face)
    corners = np.array([(x0, 0.0215, z0), (x1, 0.0215, z0), (x1, 0.0215, z1), (x0, 0.0215, z1)])
    p.add(corners, [(0, 1, 2, 3)], "screen", np.array([(0.25, 0.36, 0.75, 0.045), (0.25, 0.36, 0.75, 0.045), (0.34, 0.46, 0.85, 0.055), (0.34, 0.46, 0.85, 0.055)]), uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float))
    # Slits for the warmth: in the shoulder and in the lid behind it
    q0, q1 = np.array([d * 0.42, h * 0.975]), np.array([d * 0.66, h * 0.8])
    for i in range(7):
        a_, b_ = (q0 + (q1 - q0) * (0.14 + 0.11 * i + o) for o in (0, 0.045))
        k = w * (0.36 - 0.012 * i)
        p.poly([(-k, a_[0], a_[1] + 0.0012), (k, a_[0], a_[1] + 0.0012), (k, b_[0], b_[1] + 0.0012), (-k, b_[0], b_[1] + 0.0012)], "plastic", dim(dark, 0.18))
    # Under the glass: a flap let down over three sockets, plugs in them; a row of keys, the lamp that says it is on, a maker's plate without a maker
    z = 0.052
    p.box((0.055, -0.0008, 0.024), (0.205, 0.002, 0.072), "plastic", dim(dark, 0.25), skip="klrtb")
    p.bevel_box((0.054, -0.036, 0.0185), (0.206, -0.0005, 0.0225), 0.0015, "plastic", dark)
    ends = []
    for i, hue in enumerate(AV):
        q = (0.09 + 0.032 * i, -0.0318, z)
        with at(p, (q[0], 0, z), pitch=90):
            p.lathe([(0.0092, -0.001), (0.0092, 0.0016), (0.0072, 0.002), (0.0042, 0.002)], "plastic", 18, tint=srgb(hue, "plastic"))
            p.lathe([(0.0041, -0.001), (0.0041, 0.004)], "chrome", 12)
        with aimed(p, q, (0, 1, 0)):
            rca(p, hue, 9, plugged_in=True)
        ends.append(q)
    # Three leads droop over the flap and the edge of the table, and are one from there on
    drop = np.array([(0.124, -0.079, -0.2), (0.123, -0.0785, -0.075), (0.122, -0.078, -0.055)])
    for q, o in zip(ends, sorted(split(p, drop, CORD, (0, -1, 0)), key=lambda c: c[0])):
        cable(p, [q, (q[0], q[1] - 0.011, q[2] - 0.0015), (q[0] * 0.55 + o[0] * 0.45, -0.068, z - 0.03), (o[0], -0.079, 0.003), (o[0], o[1], o[2])], 0.0017, srgb("#1b1b1e", "plastic"), 5, 5)
    PLUGS[:] = [p.world(drop[2] - (0, 0, 0.008)), p.world(drop[0])]
    for i in range(6):
        p.bevel_box((-0.2 + 0.03 * i, -0.004, 0.044), (-0.178 + 0.03 * i, 0.002, 0.055), 0.0015, "plastic", srgb("#4a4a50", "plastic"))
        quad(p, -0.194 + 0.03 * i, 0.06, -0.184 + 0.03 * i, 0.0625, "plastic", srgb("#8a8a8c", "plastic"), -0.0006)
    quad(p, -w * 0.45, 0.046, -w * 0.45 + 0.007, 0.053, "lit", glow("#ff2010", 2.5), -0.0008)
    p.bevel_box((-0.03, -0.0015, h - 0.027), (0.03, 0.001, h - 0.018), 0.001, "chrome", (0.4, 0.4, 0.41, 0))
    for s in (-1, 1):
        p.box((s * e * 0.7 - 0.03, 0.02, 0), (s * e * 0.7 + 0.03, 0.1, 0.012), "rubber", skip="bt")
    a.lamp("tv", (0, -0.14, cz), much, (0.63, 0.75, 1.0), 0.14, room)
    a.sound("tv", (0, 0, cz))
    return [[round(float(q), 4) for q in p.world(c)] for c in corners]


def aerial(p: Mesh) -> None:
    """Rabbit's ears on their own foot, one drawn out further than the other."""
    p.lathe([(0.055, 0), (0.055, 0.006), (0.047, 0.016), (0.026, 0.03), (0.018, 0.034), (0.0005, 0.036)], "plastic", 16, tint=srgb("#1c1c20", "plastic"))
    p.lathe([(0.0555, 0.0035), (0.0562, 0.006), (0.0525, 0.0085)], "chrome", 16, tint=(0.4, 0.38, 0.32, 0))
    for way, long in (((-0.62, 0.1, 0.9), 0.74), ((0.42, -0.06, 0.95), 0.58)):
        way = np.array(way) / np.linalg.norm(way)
        o = np.array([0.014 * np.sign(way[0]), 0, 0.032])
        ball(p, o, 0.009, "chrome", (0.42, 0.41, 0.4, 0), 8, 5)
        q = [o + way * long * k for k in (0, 0.34, 0.345, 1.0)]
        p.tube(q, [0.0033, 0.0033, 0.0022, 0.0018], "chrome", 5, (0.5, 0.5, 0.5, 0), caps=False)
        ball(p, q[-1], 0.0045, "chrome", (0.5, 0.5, 0.5, 0), 6, 4)


def basket(p: Mesh, rng: np.random.Generator) -> None:
    """Willow, oblong, a plait for a rim and two grips; what they mean to read is in it, on its edge."""
    n, rows, tall = 32, 8, 0.24
    t = np.arange(n) / n * 2 * math.pi
    sup = lambda k: np.sign(k) * np.abs(k) ** 0.62  # nearly a rectangle
    way = np.c_[sup(np.cos(t)), sup(np.sin(t))]
    size = lambda z: np.array([0.175 + 0.03 * z / tall, 0.115 + 0.022 * z / tall])
    cane = srgb("#a8743c", "wood_raw")
    v, f, ink_ = [], [], []
    for j in range(rows + 1):  # each rod goes before one stake and behind the next, the row above the other way round
        z = 0.006 + (tall - 0.006) * j / rows
        k = 0.0055 * np.where((np.arange(n) // 2 + j) % 2, 1, -1)
        v.append(np.c_[way * (size(z) + 0) + way / np.linalg.norm(way, axis=1, keepdims=True) * k[:, None], np.full(n, z)])
    for j in range(rows):
        for i in range(n):
            f.append((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))
            ink_.append(dim(cane, (1.12 if (i // 2 + j) % 2 else 0.7) * float(rng.uniform(0.9, 1.1))))
    patch(p, np.vstack(v), f, "wood_raw", ink_, smooth=True)
    inner = [np.c_[way * (size(z) - 0.012), np.full(n, z)][::-1] for z in (0.012, tall)]
    loops(p, inner, "wood_raw", [dim(cane, 0.3), dim(cane, 0.55)])
    p.poly(inner[0][::-1], "wood_raw", dim(cane, 0.25))
    t = np.arange(2 * n) / (2 * n) * 2 * math.pi
    round_ = np.c_[sup(np.cos(t)), sup(np.sin(t))]
    rim = np.c_[round_ * (size(tall) - 0.004), tall + 0.004 + 0.003 * np.sin(np.arange(2 * n) * math.pi / 4)]
    p.tube(np.vstack([rim, rim[:1]]), 0.0105, "wood_raw", 8, dim(cane, 0.95), caps=False)
    for s in (-1, 1):
        p.tube([(s * 0.2, -0.045, tall + 0.002), (s * 0.206, -0.035, tall + 0.04), (s * 0.206, 0.035, tall + 0.04), (s * 0.2, 0.045, tall + 0.002)], 0.0085, "wood_raw", 6, dim(cane, 0.85), caps=False)
    # Weeklies: thin, soft, bowed, covers one can almost read
    y = -0.088
    for i, (hue, w, h, lean) in enumerate((("tv_week", 0.19, 0.245, -7), ("mag_knit", 0.205, 0.262, -5), ("mag_radio", 0.21, 0.268, -4), ("#d8d0c0", 0.19, 0.255, -2), ("mag_home", 0.21, 0.276, 2), ("#3a5a3a", 0.205, 0.27, 3), ("mag_rail", 0.2, 0.262, 5), ("mag_fish", 0.21, 0.272, 8))):
        thick = 0.006 + 0.004 * (i * 5 % 3)
        with at(p, (0.018 * math.sin(i * 2.4), y, 0.016), pitch=-lean, roll=2.2 * math.sin(i * 1.9)):
            bow = lambda u, v, i=i: 0.006 * math.sin(i * 1.3 + 1) * np.sin(u * math.pi) + 0.01 * (v > 0.99) * np.sin(u * 3)
            face_ = lambda u, v, w=w, h=h, bow=bow: np.c_[(u - 0.5) * w, bow(u, v), v * h]
            if hue[0] != "#":
                covered(p, "wares", hue, w, h, face_, 4, 3)
            else:
                p.grid(face_, 4, 3, "paper", ink(hue))
            p.grid(lambda u, v, f_=face_, t_=thick: f_(1 - u, v) + (0, t_, 0), 4, 3, "paper", dim(ink(hue if hue[0] == "#" else "#a83a34"), 0.9))
            top = face_(np.linspace(0, 1, 5), np.ones(5))
            p.add(np.vstack([top, top + (0, thick, 0)]), [(j, j + 1, 6 + j, 5 + j) for j in range(4)], "paper", (0.95, 0.92, 0.84, 0))
            for s, x in ((-1, -w / 2), (1, w / 2)):
                p.poly([(x, 0, 0), (x, 0, h), (x, thick, h), (x, thick, 0)][::-s], "paper", (0.9, 0.86, 0.78, 0) if s > 0 else dim(ink(hue if hue[0] == "#" else "#a83a34"), 0.9))
        y += thick + 0.0135


def spectacles(p: Mesh) -> None:
    """Folded open on their arms, lenses up against the light; middle of the bridge at the origin, on z 0."""
    horn = srgb("#4a2c18", "plastic")
    q = np.linspace(0, 2 * math.pi, 15)
    for s in (-1, 1):
        ring = np.c_[s * 0.032 + 0.0235 * np.cos(q) * (1 + 0.06 * np.sin(q)), 0 * q, 0.021 + 0.0195 * np.sin(q)]
        p.tube(ring, 0.0016, "plastic", 5, horn, caps=False)
        p.clear(points=[tuple(k) for k in ring[:-1]])
        p.tube([(s * 0.056, 0.0, 0.03), (s * 0.06, 0.004, 0.031), (s * 0.062, 0.06, 0.02), (s * 0.063, 0.105, 0.007), (s * 0.062, 0.128, 0.002)], [0.0024, 0.0022, 0.0015, 0.0015, 0.0022], "plastic", 5, horn)
    p.tube([(-0.0095, 0, 0.026), (0, -0.002, 0.03), (0.0095, 0, 0.026)], 0.0018, "plastic", 5, horn, caps=False)


def crossword(p: Mesh) -> None:
    """Tonight's puzzle, the page folded in four; a third of it is done."""
    for i in range(3):
        p.bevel_box((-0.085 - 0.001 * i, -0.115, 0.0 + 0.0016 * i), (0.085, 0.115 - 0.002 * i, 0.0016 + 0.0016 * i), 0.0006, "paper", ink("#cfc8b4"))
    with flatly(p, 0, 0, 0.0049):
        n, s, x0, z0 = 9, 0.0125, -0.056, -0.022
        quad(p, x0 - 0.001, z0 - 0.001, x0 + n * s + 0.001, z0 + n * s + 0.001, "paper", ink("#2a2620"), -0.0002)
        for i in range(n):
            for j in range(n):
                if (i * 7 + j * 5 + i * j) % 6 and ((n - 1 - i) * 7 + (n - 1 - j) * 5 + (n - 1 - i) * (n - 1 - j)) % 6:
                    quad(p, x0 + i * s + 0.0006, z0 + j * s + 0.0006, x0 + (i + 1) * s - 0.0006, z0 + (j + 1) * s - 0.0006, "paper", ink("#d8d2c0"), -0.0004)
        write(p, "SNOW", x0 + 0.003, z0 + 7 * s + 0.0025, 0.0075, ink("#2a3a6a"), -0.0006, 0.14)
        for k in range(7):
            for x in (-0.07, 0.005):
                quad(p, x, -0.035 - 0.01 * k, x + 0.06 - 0.012 * (k * 5 % 3), -0.033 - 0.01 * k, "paper", ink("#6a665c"), -0.0002)


def low_table(p: Mesh, w: float, d: float, h: float) -> None:
    """Maple, colonial, of the year they married: round corners, a moulded edge, turned legs with a rail between them. Rings of cups in its wax."""
    t = (0.5, 0.4, 0.32, 0)
    top = lambda g, z: raise_(oblong(-w / 2 + g, -d / 2 + g, w / 2 - g, d / 2 - g, max(0.05 - g, 0.02), 4), z)
    loops(p, [top(0.014, h - 0.03), top(0.004, h - 0.026), top(0.0, h - 0.018), top(0.0015, h - 0.01), top(0.007, h - 0.0065), top(0.0085, h - 0.0015), top(0.012, h)], "oak", [dim(t, k) for k in (0.7, 0.8, 0.95, 1.0, 0.75, 1.15, 1.05)], first=True)
    for i in range(4):  # four boards, each with its own grain
        x0, y0, y1 = -w / 2 + 0.012, -d / 2 + 0.012 + (d - 0.024) * i / 4, -d / 2 + 0.012 + (d - 0.024) * (i + 1) / 4
        cut = 0.038 if i in (0, 3) else 0.0
        lo, hi = (cut, 0.0) if i == 0 else (0.0, cut)
        bow = [(cut * (1 - math.sin(a)), cut * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 4)] if cut else [(0, 0)]
        q = ([(x0 + b, y0 + a) for a, b in bow] if lo else [(x0, y0)])
        left_low = sorted(q, key=lambda k: -k[1])
        right_low = [(-x, y) for x, y in left_low][::-1]
        r = ([(x0 + b, y1 - a) for a, b in bow] if hi else [(x0, y1)])
        left_high = sorted(r, key=lambda k: -k[1])
        right_high = [(-x, y) for x, y in left_high][::-1]
        p.poly([(x, y, h) for x, y in (*left_low, *right_low, *right_high, *left_high)], "oak", dim(t, (1.02, 1.09, 0.99, 1.05)[i]))
        p.uvs[-1] = p.uvs[-1][:, ::-1] + (0.21 * i, 0.37 * i)
    for i in range(1, 4):
        y = -d / 2 + 0.012 + (d - 0.024) * i / 4
        level(p, -w / 2 + 0.013, y - 0.0007, w / 2 - 0.013, y + 0.0007, h + 0.0002, "oak", dim(t, 0.5))
    for x, y, r in ((-0.31, -0.13, 0.036), (0.05, 0.14, 0.036), (0.09, 0.12, 0.036)):
        p.lathe([(r, h + 0.0003), (r - 0.0035, h + 0.0004)], "oak", 20, (x, y, 0), dim(t, 1.35))
    a, b = w / 2 - 0.085, d / 2 - 0.075
    p.box((-a, -b, h - 0.085), (a, b, h - 0.028), "oak", dim(t, 0.88), skip="bt")
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.lathe([(0.012, 0), (0.0175, 0.012), (0.02, 0.03), (0.0145, 0.055), (0.0225, 0.19), (0.0165, 0.232), (0.0245, 0.248), (0.0165, 0.262), (0.026, 0.285), (0.026, h - 0.03)], "oak", 11, (sx * a, sy * b, 0), t)
        p.tube([(sx * a, -b, 0.1), (sx * a, 0, 0.1), (sx * a, b, 0.1)], [0.008, 0.0135, 0.008], "oak", 8, t, caps=False)
    p.tube([(-a, 0, 0.1), (0, 0, 0.1), (a, 0, 0.1)], [0.009, 0.014, 0.009], "oak", 8, t, caps=False)


def lamp_stand(p: Mesh, h: float) -> None:
    """Round, dark, one of a pair out of his mother's house: a rim that keeps things from rolling, three legs bowed out, a small shelf where they cross."""
    t = (0.72, 0.6, 0.5, 0)
    p.lathe([(0.0005, h - 0.024), (0.168, h - 0.022), (0.186, h - 0.014), (0.19, h - 0.006), (0.187, h + 0.004), (0.18, h)], "walnut", 26, tint=t)
    disc(p, (0, 0, h), 0.18, "walnut", dim(t, 1.06), 26)
    p.lathe([(0.0005, 0.186), (0.098, 0.188), (0.106, 0.194), (0.104, 0.202), (0.0005, 0.2025)], "walnut", 20, tint=t)
    for i in range(3):
        q = math.radians(90 + 120 * i)
        c, s = math.cos(q), math.sin(q)
        p.tube(bend([(0.135 * c, 0.135 * s, h - 0.02), (0.138 * c, 0.138 * s, h * 0.75), (0.108 * c, 0.108 * s, h * 0.45), (0.1 * c, 0.1 * s, 0.195), (0.128 * c, 0.128 * s, 0.05), (0.158 * c, 0.158 * s, 0.008)], 2), [0.0155, 0.0155, 0.015, 0.0135, 0.012, 0.012, 0.0125, 0.0115, 0.0105, 0.0105, 0.0125], "walnut", 7, dim(t, 0.92))


def ball_of_paper(p: Mesh, r: float, tint: tuple, seed: int = 0) -> None:
    """Wrapping, torn off and crushed in one hand: ridges that meet in points, small facets, here and there its white side; lies on z 0."""
    rng, n, m = np.random.default_rng(seed), 17, 11
    a, q = np.meshgrid(np.linspace(0, math.pi, m + 1), np.arange(n) / n * 2 * math.pi, indexing="ij")
    q = q + np.pi / n * (np.arange(m + 1) % 2)[:, None]
    o = np.stack([np.sin(a) * np.cos(q), np.sin(a) * np.sin(q), -np.cos(a)], -1)
    ways = rng.normal(size=(9, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    fold = np.abs(o @ ways.T - rng.uniform(-0.6, 0.6, 9))  # along each of nine great creases it is pressed in
    k = 1.06 - (0.17 * np.exp(-((fold / 0.13) ** 2))).max(-1) + 0.055 * rng.uniform(-1, 1, a.shape) * np.sin(a)
    v = (o * k[..., None] * r * (1, 0.9, 0.84)).reshape(-1, 3)
    v[:, 2] -= v[:, 2].min()
    f, tone = [], []
    white = rng.normal(size=3)
    for j in range(m):
        for i in range(n):
            s = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + i), (j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)]
            if j % 2:
                s = [(j * n + i, (j + 1) * n + (i + 1) % n, (j + 1) * n + i), (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n)]
            f += s[1:] if j == 0 else s[:1] if j == m - 1 else s
            inner = float(o[j, i] @ white) > 1.0 + 0.3 * math.sin(i * 1.7 + j)
            tone += [dim((0.78, 0.75, 0.68, 0) if inner else tint, float(rng.uniform(0.78, 1.12))) for _ in range(len(f) - len(tone))]
    patch(p, v, f, "paper", tone, smooth=False)


def bracket(p: Mesh, deep: float, tall: float, t: tuple, wide: float = 0.022) -> None:
    """Sawn from an inch board to a curve and a scroll: under a shelf at z 0, against the wall at y 0."""
    curve = [(-0.012, -tall), (-0.026, -tall + 0.006), (-0.03, -tall + 0.02), (-0.024, -tall + 0.034), (-0.03, -tall * 0.6), (-deep * 0.45, -tall * 0.36), (-deep * 0.8, -0.034), (-deep, -0.03), (-deep, 0), (0, 0), (0, -tall)]
    n = len(curve)
    v = np.array([(s * wide / 2, y, z) for s in (-1, 1) for y, z in curve])
    p.poly(v[:n], "oak", dim(t, 0.94)), p.poly(v[n:][::-1], "oak", dim(t, 0.94))
    p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(7)], "oak", t, smooth=True)


SCREEN: list[list[float]] = []
PLUGS: list[np.ndarray] = []
"""Where the camcorder's lead leaves the set: its upper end, and how it hangs."""
AV, CORD = ("#c8a818", "#c8c4b8", "#a81818"), 0.0032
"""Picture, left, right; and how thick their lead is, from its middle."""
STEAM: list[list[float]] = []
EVE: list[list] = []
"""What the page puts down by itself, as eve.py builds it: name, place, degrees, and 1 if it is there only once he has been."""


def recorder_and_tapes(a: Asset, rng: np.random.Generator) -> None:
    """Under the set: the recorder that has blinked 12:00 since it was bought, what was looked at last on top of it, and beside it what they have, written on by all four."""
    p = a.near
    with at(p, (-0.18, -0.05, 0.165)):
        CLOCK[:] = [video_recorder(p)]
        with at(p, (-0.04, -0.04, 0.0925), 4):
            video_tapes(p, (1, 3), stand=False, seed=2)
    with at(p, (0.1, -0.19, 0.166)):
        video_tapes(p, (4, 2, 5, 7, 6, 8), seed=5)


CLOCK: list = []
"""Where its numbers burn: tonight.py has them blink."""


def living(a: Asset) -> None:
    from girl import drawn  # girl.py takes `woven` from here

    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(29)
    c = Room(a, 5.35, 4.12, CEIL, 29, {"name": "living", "window": (1.95, 2.4, 1.45, 0.55), "lights": "multi"})
    # Heavy lined drapes, bought with the house; the right one was pushed aside for the tree and never quite fell back.
    with at(p, (-2.45, 0.30, 0), 180):  # their room side toward the room: seen from it, left and right change places
        for x0, x1, seed, lean in ((-1.56, -1.02, 3, 0.05), (1.02, 1.56, 8, -0.02)):
            drawn(p, x0, x1, 0.05, 2.12, srgb("#b8a070", "curtain"), full=2.1, seed=seed, lean=lean, folds=5, frill=0.0)
        p.tube([(-1.66, 0, 2.135), (1.66, 0, 2.135)], 0.013, "chrome", 8, srgb("#8a6a34", "chrome"))
        for x in (-1.66, 1.66):
            p.lathe(rounded([(0.0005, 0), (0.026, 0.012), (0.03, 0.03), (0.012, 0.05), (0.0005, 0.056)]), "chrome", 12, (x, 0, 2.107), srgb("#8a6a34", "chrome"))
            p.tube([(x * 0.96, 0, 2.135), (x * 0.96, 0.1, 2.135)], 0.007, "chrome", 5, srgb("#8a6a34", "chrome"))
        for k in range(18):
            x = (-1.55 + 0.062 * k) if k < 9 else 1.05 + 0.062 * (k - 9)
            p.tube([(x + 0.017 * math.cos(q), 0.004 * math.sin(q * 2), 2.13 + 0.019 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 9)], 0.0022, "chrome", 3, srgb("#8a6a34", "chrome"), caps=False)
    # --- The tree, at the glass: its good side to the room, but the street has to see one too
    tx, ty = -1.46, 0.97
    with at(p, (tx, ty, 0)):
        tree(a, "living", rng, h=2.2, r=0.76, lights="multi", minis=60, c7=26, balls=52, strands=26, tinsel=4, fronds=112, seen=82, string=60, whole=True)
        for x, y, z, much in ((0.2, 0.3, 0.75, 0.06), (0.16, 0.2, 1.25, 0.05), (0.1, 0.12, 1.65, 0.034)):  # so many small bulbs among the boughs light its heart: gathered into three
            a.lamp("figure", (x, y, z), much, (1, 0.45, 0.16), 0.08, "living")
        a.solid_circle((0, 0), 0.42)
    for x, y, yaw, w, d, h, paper, stack in ((-2.19, 1.375, 14, 0.4, 0.3, 0.2, 0, 0), (-2.16, 1.395, -9, 0.3, 0.24, 0.11, 4, 0.203), (-2.32, 0.92, -22, 0.34, 0.26, 0.15, 6, 0), (-1.75, 1.62, 32, 0.32, 0.22, 0.1, 3, 0), (-1.32, 1.71, -12, 0.42, 0.24, 0.17, 1, 0), (-1.3, 1.72, 9, 0.22, 0.2, 0.09, 5, 0.173),
                                          (-0.92, 1.42, 40, 0.26, 0.26, 0.24, 2, 0), (-2.2, 0.5, 5, 0.3, 0.22, 0.22, 7, 0)):
        # Whoever stands by the trunk has one edge on the cloth that lies round it
        to, far = (tx - x, ty - y), math.hypot(tx - x, ty - y)
        under = (x, y) in ((-2.19, 1.375), (-1.32, 1.71))  # another stands on it: it lies beside the cloth, and no bow
        up = 0.0 if stack or under else math.degrees(0.021 / max(w, d)) * (far < 0.86)
        cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        lean = np.array([cos * to[0] + sin * to[1], cos * to[1] - sin * to[0]]) / far * up
        with at(p, (x, y, stack + (0.011 if up else 0)), yaw, pitch=float(lean[1]), roll=float(-lean[0])):
            present(p, w, d, h, rng, paper, bow=not under and (x, y) not in ((-2.32, 0.92), (-2.2, 0.5)))  # no bow on what stands behind the trunk
    with at(p, (-1.72, 1.62, 0.1), 32):  # somebody has been at this one, just the one corner
        p.poly([(0.05, -0.112, -0.012), (0.161, -0.112, -0.05), (0.161, -0.111, 0.001), (0.09, -0.111, 0.001)], "paper", ink("#30508a"))
        p.grid(lambda u, v: np.c_[0.05 + 0.1 * u, -0.112 - 0.05 * v, -0.012 + 0.03 * v - 0.03 * u + 0.012 * np.sin(u * 9)], 3, 2, "paper", (0.8, 0.77, 0.7, 0))
    # --- What is left out for him, on her own small chair by the tree
    with at(p, (-2.56, 0.62, 0), 158):
        put(p, borrow("chair"), scale=0.72)
        top = 0.345
        with at(p, (0.0, -0.02, top)):
            level(p, -0.15, -0.14, 0.15, 0.13, 0.001, "cloth_plain", srgb("#a8262a", "cloth_plain"))
            # The plate, the glass and the carrot are eve.py's: the page changes them once he has been
            cookies(Mesh(), rng, 5)  # only so that all the dice after it fall as they did
            EVE.append(["eve_before", *(round(float(q), 4) for q in p.world((0, 0, 0))), 158, 0])
            EVE.append(["eve_after", *(round(float(q), 4) for q in p.world((0, 0, 0))), 158, 1])
        a.solid_circle((0, 0), 0.2, 0.9)
    EVE.append(["eve_gift", *(round(float(q), 4) for q in p.world((-0.86, 1.80, 0))), 11, 1])
    # --- The sofa against the far wall, the quilt, the two lamps, his ducks over it
    sx = -2.28
    with at(p, (sx, 3.84, 0)):
        k = len(p.faces)
        couch(p, 2.0)
        a.solid_box(-1.0, -0.45, 1.0, 0.46, 0.9)
        granny(p, range(k, len(p.faces)), ("#2a2420", "#c89030", "#a83c24", "#3a6a4a", "#c8bca0", "#34507a"))
        with at(p, (-0.575, -0.045, 0.462), -10, pitch=-15):
            cushion(p, 0.42, "plaid", (0.9, 0.62, 0.5, 0))
        with at(p, (-0.12, -0.06, 0.462), 12):  # a book on its face
            for s in (-1, 1):  # two thick halves leaning on each other, the boards standing out round the pages
                for x, y, z0, t, tint in ((0.112, 0.082, 0.0, 0.004, ink("#2e4632")), (0.106, 0.077, -0.013, 0.013, (0.95, 0.9, 0.78, 0))):
                    v = [(0, -y, 0.046 + z0), (s * x, -y, 0.016 + z0), (s * x, y, 0.016 + z0), (0, y, 0.046 + z0)]
                    v += [(a_, b_, c_ + t) for a_, b_, c_ in v]
                    f = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)]
                    p.add(np.array(v), f if s > 0 else [q[::-1] for q in f], "paper", tint)
            p.tube([(0, -0.082, 0.047), (0, 0.082, 0.047)], 0.006, "paper", 6, ink("#22351f"))
        with at(p, (0.2, -0.32, 0.462), -8):  # knitting put down in the middle of a row: one small sock is done
            knitting(p)
    with on(p, "N", sx, 4.30, 1.62, roll=0.7):
        framed(p, "prints", "ducks", 0.93, None, "walnut", (0.62, 0.52, 0.44, 0.1), 0.05, 0.045)
    for s, much in ((-1, 0.17), (1, 0.3)):
        with at(p, (sx + s * 1.3, 4.0, 0), 7 * s):
            lamp_stand(p, 0.595)
            a.solid_circle((0, 0), 0.16)
            with at(p, (0, 0, 0.595)):
                lamp_table(a, "living", "ginger", 0.68, much)
                foot = p.world((0.045 * -s, 0.068, 0.008))
            if s > 0:
                with at(p, (-0.13, -0.12, 0.597), 30):
                    photo(p, 0.11, 0.14, "school3", "metal", srgb("#a8843c", "metal"), 0.01, stand=True)
            else:
                with at(p, (0.105, -0.135, 0.597), -24):  # his glasses on the paper's crossword
                    crossword(p)
                    with at(p, (0.012, -0.075, 0.0052), 14):
                        spectacles(p)
        x_, wall_ = sx + s * 1.3, -3.95 if s < 0 else -1.0  # its flex, down behind and to the socket
        with on(p, "N", wall_, 4.30, 0.3):
            end = plugged(p, s < 0, "#c8bca0")
        flex(p, [foot, (x_ - 0.05 * s, 4.19, 0.6), (x_ - 0.03 * s, 4.215, 0.42), ((x_ + wall_) / 2, 4.225, 0.06), (wall_ + 0.02, 4.25, 0.05), (wall_, 4.268, 0.15), end], "#c8bca0")
    with on(p, "N", sx, 4.30, 2.17):
        cards(c, 1.9, 11)
    for s, what in ((-1, "wedding"), (1, "baby")):
        with on(p, "N", sx + s * 0.76, 4.30, 1.6, roll=-1.2 * s):
            photo(p, 0.25, 0.32, what, "walnut", border=0.022, mount=0.018)
    # --- The low table: cocoa for two, one of them hardly touched
    with at(p, (-2.4, 2.78, 0), -4):
        top = 0.41
        low_table(p, 1.04, 0.54, top)
        a.solid_box(-0.48, -0.24, 0.48, 0.24, top)
        with at(p, (0.18, -0.07, top)):
            for i, (x, y, hue) in enumerate(((0, 0, "#8c1a1c"), (0.15, 0.1, "#1e4a30"))):
                with at(p, (x, y, 0), 60 - 130 * i):
                    p.lathe([(0.05, 0.0004), (0.052, 0.0016), (0.0518, 0.0042), (0.05, 0.005), (0.0465, 0.0048), (0.0455, 0.0038), (0.0004, 0.0038)], "oak", 28, tint=(0.3, 0.24, 0.2, 0))  # a slice of a branch, waxed
                    with at(p, (0, 0, 0.0039)):
                        z = cup(p, srgb(hue, "trim"), inside="#4a2814", full=(0.87, 0.82)[i])
                        for k in range(6 - 3 * i):
                            t = k * 1.05 + 0.4 * math.sin(k * 5)
                            r_ = 0.0215 - 0.009 * (k % 3 == 2)
                            with at(p, (r_ * math.cos(t), r_ * math.sin(t), z + 0.0012 * (k % 2)), 50 * k, pitch=11 * math.sin(k * 2.2), roll=13 * math.cos(k * 1.7)):
                                p.lathe([(0.0058, -0.004), (0.0071, -0.0015), (0.0074, 0.003), (0.0068, 0.0066), (0.0048, 0.0083), (0.0004, 0.0086)], "trim", 10, tint=dim((0.68, 0.66, 0.62, 0), 1 - 0.05 * (k % 2)))
                    STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.1))])
        with at(p, (-0.3, 0.02, top), 18):  # what is on tonight
            for i, hue in enumerate(("#c8bca0", "#24406e")):
                with at(p, (0.01 * i, 0, 0.004 * i), 11 * i):
                    p.box((-0.065, -0.09, 0), (0.065, 0.09, 0.005), "paper", ink(hue), skip="b")
            with flatly(p, 0.01, 0, 0.0095, 11):
                hang(p, "wares", "tv_week", 0.128, 0.178, -0.0005)
        with at(p, (-0.08, -0.12, top), 64):  # its clicker
            p.bevel_box((-0.026, -0.09, 0), (0.026, 0.09, 0.022), 0.006, "plastic", srgb("#1c1c20", "plastic"))
            for i in range(10):
                level(p, -0.017 + 0.013 * (i % 3), -0.06 + 0.026 * (i // 3), -0.009 + 0.013 * (i % 3), -0.045 + 0.026 * (i // 3), 0.0226, "plastic", srgb("#8a8a90" if i else "#b02820", "plastic"))
        with at(p, (0.40, -0.14, top), -20):  # a cracker bowl of nuts, and the cracker for them
            p.lathe([(0.04, 0), (0.044, 0.008), (0.072, 0.022), (0.09, 0.042), (0.095, 0.052), (0.092, 0.055), (0.086, 0.05), (0.066, 0.028), (0.0005, 0.014)], "walnut", 22)
            for i in range(9):
                t = i * 2.4
                with at(p, (0.017 * i**0.6 * math.cos(t), 0.017 * i**0.6 * math.sin(t), 0.036 + 0.006 * (i % 2)), 77 * i, pitch=40 + 50 * math.sin(i)):  # walnuts: pointed at one end
                    nut = dim((0.42, 0.3, 0.2, 0), 0.8 + 0.1 * (i % 5))
                    p.lathe([(0.0004, -0.0172), (0.0052, -0.0152), (0.0112, -0.009), (0.0138, 0.0), (0.0116, 0.0088), (0.0062, 0.0152), (0.0004, 0.0188)], "oak", 12, tint=nut)
    # --- His chair, her father's cardigan on it
    with at(p, (-3.76, 1.14, 0), 62):
        cardigan(p, recliner(p))
        a.solid_box(-0.36, -0.36, 0.36, 0.36, 1.0)
    # --- The set, plugged into nothing now
    with on(p, "W", -4.38, 2.47), at(p, (0, -0.24, 0), -4):
        table(p, 0.84, 0.44, 0.5, "oak", (0.44, 0.35, 0.28, 0), shelf=True)
        a.solid_box(-0.43, -0.25, 0.43, 0.25)
        with at(p, (-0.02, -0.17, 0.5)):
            SCREEN[:] = tube_set(a, 0.66, "living", 0.16)
        recorder_and_tapes(a, rng)
        with at(p, (-0.2, -0.05, 0.5 + 0.66 * 0.82), 8):
            aerial(p)
        with at(p, (0.1, -0.08, 0.5 + 0.66 * 0.82), -16):  # this year's, still blank, and the pen for it
            p.box((-0.1, -0.05, 0), (0.1, 0.06, 0.026), "paper", ink("#24406e"), skip="b")
            with at(p, (-0.03, -0.055, 0.0265)):
                tape(p, "")
    with on(p, "W", -4.40, 1.98, 0.3):  # set and recorder
        ends = [plugged(p, k) for k in (True, False)]
    flex(p, [(-4.27, 2.38, 0.72), (-4.345, 2.32, 0.55), (-4.36, 2.12, 0.2), (-4.355, 2.0, 0.13), ends[0]], r=0.0032)
    flex(p, [(-4.33, 2.42, 0.2), (-4.35, 2.2, 0.12), (-4.34, 2.03, 0.1), (-4.352, 1.985, 0.2), ends[1]])
    # The lead goes over the carpet to where she stood, and ends in three
    top, low = (np.linalg.solve(p.frames[-1], [*q, 1])[:3] for q in PLUGS)
    way = cable(p, [top, low, (low[0] + 0.004, low[1] - 0.002, 0.07), (-3.835, 2.545, 0), (-3.775, 2.42, 0), (-3.72, 2.27, 0), (-3.6, 2.13, 0), (-3.44, 2.14, 0), (-3.31, 2.03, 0), (-3.24, 1.89, 0), (-3.1, 1.81, 0), (-2.99, 1.77, 0), (-2.94, 1.7, 0)], CORD, None, 7, 7, floor=0)
    for hue, o, bow, tip, turn in zip(AV, split(p, way, CORD), ((-2.873, 1.652), (-2.905, 1.622), (-2.945, 1.636)), ((-2.818, 1.655), (-2.876, 1.578), (-2.968, 1.594)), (22, -52, -128)):
        to = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn)), 0])
        c = np.array([*tip, 0.0])
        cable(p, [o, (o + (*bow, 0.0036)) / 2 + (0.004, 0, 0), (*bow, 0.0037), c - to * 0.014 + (0, 0, 0.0044), c + (0, 0, RCA + 0.0012)], 0.0017, None, 5, 5, floor=0)
        with aimed(p, c + (0, 0, RCA + 0.0012), to, 30 * turn % 50):
            rca(p, hue, 8)
    tripod(p, -2.86, 1.42)
    a.solid_circle((-2.86, 1.42), 0.16, 1.2)
    # --- Stockings on the shelf by the chair, four, the last one very small
    with on(p, "W", -4.40, 1.3, 1.42):
        p.box((-0.62, -0.15, 0), (0.62, 0, 0.022), "oak", (0.42, 0.34, 0.28, 0), skip="k")
        for x in (-0.55, 0.55):
            with at(p, (x, 0, 0)):
                bracket(p, 0.13, 0.15, (0.42, 0.34, 0.28, 0))
        for i, (x, hue, tall) in enumerate(((-0.42, "#6e1014", 0.42), (-0.13, "#17452a", 0.42), (0.15, "#7e1416", 0.4), (0.4, "#c8b890", 0.24))):
            with at(p, (x, -0.152, 0.004), roll=float(rng.uniform(-3, 3))):
                stocking(p, srgb(hue, "wool"), tall=tall, full=0.12, stripes=(0.8, 0.76, 0.68, 0) if i == 1 else None)
        for x, k, hue in ((-0.45, 1.0, "#d8c8a8"), (-0.2, 1.2, "#8a3a30"), (0.12, 0.9, "#c8b890")):
            with at(p, (x, -0.07, 0.022), 14 * k - 10):
                cottage(p, k, hue)
        a.lamp("figure", (-0.18, -0.2, 0.1), 0.02, (1, 0.5, 0.16), 0.05, "living")
        with at(p, (0.42, -0.08, 0.022), -12):
            photo(p, 0.13, 0.17, "four", "metal", srgb("#a8843c", "metal"), 0.012, stand=True)
    # --- On the carpet: the baby's afternoon
    with at(p, (-3.12, 0.82, 0), 20):
        p.grid(lambda u, v: np.c_[(u - 0.5) * 0.62, (v - 0.5) * 0.52, 0.007 + 0.005 * np.sin(u * 14) * np.sin(v * 11)], 6, 5, "wool", srgb("#8aa8b8", "wool"))
        for i, (x, y, hue) in enumerate(((0.05, 0.02, "#a83a34"), (0.112, 0.034, "#c07818"), (0.08, 0.026, "#34507a"), (-0.14, -0.1, "#3a6a4a"))):
            with at(p, (x, y, 0.01 + 0.045 * (i == 2)), 17 * i):
                block(p, hue, ("BRMSC", "ADTFE", "KOLNH", "GPSUA")[i])
        ring_stack(p, -0.12, 0.12)
    with at(p, (-2.0, 2.2, 0), 30):
        ball_of_paper(p, 0.062, ink("#1e4a30"), 4)
    with at(p, (-4.13, 1.76, 0), 84):  # a basket for what they mean to read
        basket(p, rng)
    woven(p, first)
    unseen(p, first, a.lamps)


def cushion(p: Mesh, size: float, mat: str, tint: tuple, pipe: tuple = (0.45, 0.2, 0.18, 0)) -> None:
    """Fat in the middle, pinched at its corners, a cord sewn round its edge; stands on that edge, face toward -y."""
    line = np.array([0, 0.02, 0.075, 0.17, 0.32, 0.5, 0.68, 0.83, 0.925, 0.98, 1])  # close together where it turns over to its seam

    def f(u: np.ndarray, v: np.ndarray, s: float) -> np.ndarray:
        a, b = u * 2 - 1, v * 2 - 1
        pinch = 1 - 0.1 * (1 - np.abs(a) ** 3) * np.abs(b) ** 3 - 0.1 * (1 - np.abs(b) ** 3) * np.abs(a) ** 3
        thick = 0.092 * ((1 - np.abs(a) ** 2.6) * (1 - np.abs(b) ** 2.6)).clip(0) ** 0.36
        return np.c_[a * size / 2 * pinch * s, -thick * s + 0.012 * np.sin(b * 2.2), (b * pinch + 1) * size / 2]
    for s in (1, -1):
        p.grid(lambda u, v, s=s: f(np.interp(u * 10, np.arange(11), line), np.interp(v * 10, np.arange(11), line), s), 10, 10, mat, tint)
    t = line[:-1]
    edge = np.vstack([np.c_[t, t * 0], np.c_[t * 0 + 1, t], np.c_[1 - t, t * 0 + 1], np.c_[t * 0, 1 - t], [(0, 0)]])
    p.tube(f(edge[:, 0], edge[:, 1], 1), 0.006, "cloth_plain", 5, pipe, caps=False)


def granny(p: Mesh, onto: range, colours: tuple[str, ...]) -> None:
    """Squares her mother crocheted, thrown over the back of the sofa and slid down onto the seat where somebody sat on it."""
    dye = [srgb(q, "wool") for q in colours]

    def hue(i: int, j: int) -> tuple:  # squares of four cells: dark joins, a coloured ring, a bright heart
        if i % 4 == 3 or j % 4 == 3:
            return dye[0]
        return dye[1] if (i % 4, j % 4) == (1, 1) else dye[2 + (i // 4 * 2 + j // 4 * 3) % (len(dye) - 2)]

    # It starts as a roof over the back: up from behind, over the top, down the front to the seat.
    path = np.array([(0.56, 0.52), (0.55, 1.06), (0.32, 1.12), (0.12, 0.92), (0.06, 0.62), (-0.42, 0.6)])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q = v * run[-1]
        return np.c_[0.86 - 0.78 * u + 0.1 * v, np.interp(q, run, path[:, 0]) + 0.02 * u, np.interp(q, run, path[:, 1]) + 0.02 * np.sin(u * 5)]

    let_go(p, start, 19, 35, "wool", hue, edge=dye[0], back=True, mm=1.8, onto=onto, thick=0.012, stiff=0.12, slack=1.07, seconds=1.8, rub=0.75, seed=4)


def lying(p: Mesh, way: list[tuple[float, float]], half: list[float], tall: list[float], mat: str, hue: Callable[[int], tuple], sides: int = 14, fine: int = 3, z: float = 0.0) -> None:
    """Something soft and empty that lies flat, along `way` seen from above: half how wide it is, tall how high it stands up at each point. hue: a tint for each step of `fine`; its first end is open and dark."""
    s = np.linspace(0, len(way) - 1, (len(way) - 1) * fine + 1)
    c = bend([(*q, 0) for q in way], fine)
    a, b = (np.interp(s, range(len(way)), k) for k in (half, tall))
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.arange(sides) / sides * 2 * math.pi
    u, v = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.9, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8
    rings = [q + np.outer(u * r, np.cross((0, 0, 1), e)) + np.outer((v * 0.5 + 0.5) * h, (0, 0, 1)) + (0, 0, z) for q, e, r, h in zip(c, d, a, b)]
    for i in range(len(rings) - 1):
        k = np.vstack(rings[i : i + 2])
        p.add(k, [(j, sides + j, sides + (j + 1) % sides, (j + 1) % sides)[::-1] for j in range(sides)], mat, hue(i), smooth=True)
    p.poly(rings[0] + d[0] * 0.004, mat, dim(hue(0), 0.2))


def knitting(p: Mesh) -> None:
    """One small sock is done, the second hangs on its needles as far as the ankle; the ball it comes from has rolled as far as the wool let it."""
    gold, cream = srgb("#c8a030", "wool"), srgb("#c8bca0", "wool")
    with at(p, (-0.035, 0.02, 0.003), 24):
        lying(p, [(-0.002, 0.082), (0, 0.062), (0, 0.032), (0.001, 0.006), (0.016, -0.017), (0.045, -0.024), (0.074, -0.023), (0.084, -0.022)], [0.0225, 0.0215, 0.021, 0.0245, 0.0285, 0.0205, 0.0175, 0.005], [0.008, 0.009, 0.0085, 0.011, 0.0125, 0.01, 0.0085, 0.003], "wool",
              lambda i: dim(cream, 0.84 + 0.2 * (i % 2)) if i < 5 or i > 17 or 9 <= i < 12 else gold)
    steel = srgb("#8a9aa8", "metal")
    tips = []
    for a, b, h in (((0.045, -0.1), (0.262, -0.075), 0.02), ((0.062, -0.055), (0.25, -0.118), 0.0255)):
        a, b = np.array([*a, h - 0.004]), np.array([*b, h])
        d = (b - a) / np.linalg.norm(b - a)
        p.tube([a, a + d * 0.012, b], [0.0005, 0.0026, 0.0026], "metal", 9, steel, caps=False)
        with aimed(p, b, d):
            p.lathe([(0.0026, -0.002), (0.0058, 0.0), (0.0064, 0.0028), (0.005, 0.0056), (0.0004, 0.0066)], "plastic", 14, tint=srgb("#a02020", "plastic"))
        tips.append((a, d))
    a, d = tips[1]
    across = np.cross(d, (0, 0, 1))
    for i in range(15):  # the stitches of the row, each a loop round the needle
        c = a + d * (0.042 + 0.0052 * i)
        q = np.linspace(-0.6, 2 * math.pi - 0.6, 7)
        p.tube([c + across * 0.0042 * math.cos(k) + np.array([0, 0, 0.0042 * math.sin(k)]) + d * 0.0012 * math.sin(k) for k in q], 0.0014, "wool", 3, dim(gold, 1.08), caps=False)
    top, side = a + d * 0.0395, d * 0.0765  # what is knitted hangs from them, rolls in at its edges and lies down

    def piece(u: np.ndarray, v: np.ndarray, off: float = 0.0) -> np.ndarray:
        e = np.abs(u * 2 - 1)
        z = np.interp(v, (0, 0.12, 0.4, 1), (0.0225, 0.014, 0.0065, 0.005)) + 0.004 * e**6 + 0.0014 * np.sin(u * 9 + v * 5) * v
        return top + np.outer(0.5 + (u - 0.5) * (1 - 0.1 * v), side) + np.outer(v * 0.074, across) + np.c_[0 * u, 0 * u, z - top[2] + off]
    n, m = 14, 9
    for j in range(m):
        k = np.linspace(j / m, (j + 1) / m, 2)
        g = np.vstack([piece(np.linspace(0, 1, n + 1), np.full(n + 1, w)) for w in k])
        p.add(g, [(i, n + 1 + i, n + 2 + i, i + 1) for i in range(n)], "wool", dim(gold if j not in (6, 7, 8) else cream, 0.9 + 0.14 * (j % 2)), smooth=True)
    c = (0.215, 0.055, 0.0365)
    yarn(p, c, 0.0355, gold, seed=4)
    end = a + d * 0.12
    cable(p, [end, end + (0.006, 0.012, -0.012), (0.16, -0.02, 0.0), (0.2, -0.005, 0.0), (0.243, 0.028, 0.004), (0.2495, 0.051, 0.03)], 0.0014, gold, 5, 5, mat="wool", floor=0.001)


def rolled(p: Mesh, s: int, wide: float, deep: float, mat: str, t: tuple, dark: tuple, foot: float = 0.03) -> None:
    """things.rolled_arm with no corners in its roll: straight below, rolled outward above, its front a flat piece with a cord round it. 0.2 across."""
    c, z, r = s * (wide / 2 - 0.09), 0.55, 0.112
    q = np.radians(np.linspace(-62, 238, 21))
    line = np.array([(c + s * 0.052, foot), (c + s * 0.05, 0.3), (c + s * 0.0505, 0.41), *np.c_[c + s * r * np.cos(q) * 1.06, z + r * np.sin(q)], (c - s * 0.062, 0.41), (c - s * 0.062, 0.36), (c - s * 0.066, foot)])
    y0, y1 = -deep / 2 + 0.012, deep / 2 - 0.06
    ys = [(y0, 0.95), (y0 + 0.005, 0.978), (y0 + 0.018, 0.996), (y0 + 0.04, 1.002), (y0 + 0.36, 1.03), (y0 + 0.62, 1.03), (y1 - 0.03, 1.0), (y1, 0.96)]
    mid = np.array([c, 0.44])
    rows = np.vstack([np.c_[mid[0] + (line[:, 0] - mid[0]) * k, np.full(len(line), y), mid[1] + (line[:, 1] - mid[1]) * k] for y, k in ys])
    m = len(line)
    faces = [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(len(ys) - 1) for i in range(m - 1)]
    p.add(rows, faces if s > 0 else [f[::-1] for f in faces], mat, np.c_[np.outer(np.interp(rows[:, 2], [0, 0.5, 0.67], [0.72, 0.95, 1.06]), t[:3]), np.zeros(len(rows))], smooth=True)
    front, back = rows[:m], rows[-m:]
    p.poly(front if s > 0 else front[::-1], mat, dim(t, 0.86)), p.poly(back[::-1] if s > 0 else back, mat, dim(t, 0.7))
    p.tube(front + (0, -0.001, 0), 0.0052, mat, 6, dark, caps=False)
    for k in range(9):  # gathered into the cord round the roll, a button in its middle
        b = math.radians(-40 + 31 * k)
        e = np.array([c + s * 0.018 * math.cos(b), y0 - 0.0008, z + 0.018 * math.sin(b)])
        o = np.array([c + s * 0.09 * math.cos(b), y0 - 0.0008, z + 0.085 * math.sin(b)])
        w = np.cross((0, 1, 0), (o - e) / np.linalg.norm(o - e))
        v = [e - w * 0.0012, o, e + w * 0.0012]
        p.poly(v if np.cross(v[1] - v[0], v[2] - v[0])[1] < 0 else v[::-1], mat, dim(t, 0.6))
    with at(p, (c, y0 - 0.0005, z), pitch=90):
        p.lathe([(0.0165, -0.002), (0.0175, 0.0025), (0.013, 0.0065), (0.0004, 0.0082)], mat, 16, tint=dim(t, 0.95))


def couch(p: Mesh, wide: float) -> None:
    """The burgundy one with rolled arms: things.sofa, but each cushion whole, so that one can look down between them. Front edge y -0.45, back 0.45."""
    mat, t, dark = "cloth_plain", srgb("#742c30", "cloth_plain"), srgb("#521c20", "cloth_plain")
    deep, seat, arm = 0.9, 0.44, 0.2
    p.box((-wide / 2 + 0.02, -deep / 2 + 0.05, 0.02), (wide / 2 - 0.02, deep / 2, 0.3), mat, dim(t, 0.8), skip="bk")
    pad(p, (-wide / 2 + 0.03, deep / 2 - 0.12, 0.05), (wide / 2 - 0.03, deep / 2, 0.83), 0.045, mat, dim(t, 0.8), n=4, skip="b")
    for s in (-1, 1):
        rolled(p, s, wide, deep, mat, t, dark)
    each = (wide - 2 * arm) / 3
    for i, sag in enumerate((-0.004, -0.016, 0.003)):  # the middle one is where she sits
        a, b = -wide / 2 + arm + each * i + 0.001, -wide / 2 + arm + each * (i + 1) - 0.001
        ends = ("l" if i == 0 else "") + ("r" if i == 2 else "")
        puff(p, (a, -deep / 2, 0.27), (b, deep / 2 - 0.2, seat + sag), 0.05, mat, dim(t, (1.0, 1.05, 0.96)[i]), 0.026, 4, skip="bk" + ends, wob=0.006, seed=i, piped=("ft", "fb"), pipe=dark)
        with at(p, (0, deep / 2 - 0.2, seat - 0.02), pitch=-9):
            puff(p, (a, -0.1, 0), (b, 0.1, 0.48 + sag), 0.06, mat, dim(t, (0.96, 1.0, 1.05)[i]), 0.045, 4, skip="bk" + ends, wob=0.008, seed=7 + i)


def ring_stack(p: Mesh, x: float, y: float) -> None:
    """A peg on a rocking foot, three rings on it and one beside it, each as fat as a finger."""
    p.lathe(rounded([(0.02, 0.0), (0.052, 0.005), (0.055, 0.011), (0.05, 0.0165), (0.02, 0.0175), (0.0115, 0.02), (0.0105, 0.07), (0.0095, 0.128), (0.006, 0.139), (0.0005, 0.142)], 2), "plastic", 16, (x, y, 0.01), srgb("#c8b890", "plastic"))

    def ring(c: tuple, r: float, fat: float, hue: str) -> None:
        q = np.linspace(-math.pi, math.pi, 9)
        p.lathe([(r - fat + fat * math.cos(k), fat * 0.92 * math.sin(k)) for k in q], "plastic", 20, c, srgb(hue, "plastic"))
    for i, hue in enumerate(("#a82020", "#c86a18", "#c8a818")):
        ring((x, y, 0.0405 + 0.0255 * i), 0.053 - 0.0065 * i, 0.0138, hue)
    ring((x + 0.12, y - 0.02, 0.0235), 0.0335, 0.0118, "#2f6a3a")


def block(p: Mesh, hue: str, letters: str) -> None:
    """Beech, four and a half centimetres, its corners taken off for small gums: a frame of colour and a letter on each side."""
    pad(p, (-0.0225, -0.0225, 0), (0.0225, 0.0225, 0.045), 0.005, "paint", srgb("#c0a070"), n=1)
    for k, ch in enumerate(letters):
        with at(p, (0, 0, 0), 90 * k) if k < 4 else at(p, (0, 0, 0.0225), pitch=-90), at(p, (0, 0, 0.0225 if k < 4 else 0)):
            o = np.array(oblong(-0.0168, -0.0168, 0.0168, 0.0168, 0.004, 3))
            q = np.vstack([np.c_[o[:, 0], np.full(16, -0.0228), o[:, 1]], np.c_[o[:, 0] * 0.83, np.full(16, -0.0228), o[:, 1] * 0.83]])
            p.add(q, [(i, (i + 1) % 16, 16 + (i + 1) % 16, 16 + i) for i in range(16)], "paint", srgb(hue))
            write(p, ch, 0, -0.0085, 0.017, srgb(hue), -0.0229, 0.2, mat="paint", middle=True)


def tripod(p: Mesh, x: float, y: float) -> None:
    """Hers, set low, its plate empty; it points at the tree. Legs in two draws with a clamp between, a brace on a sliding collar, a head that tilts, a handle to turn it by."""
    jet, grey, steel = srgb("#1c1c20", "plastic"), srgb("#8a8a90", "metal"), srgb("#a8a8ae", "metal")
    top, up = 0.98, np.array([0, 0, 1.0])
    p.tube([(x, y, 0.385), (x, y, top - 0.02)], 0.0105, "chrome", 10, (0.42, 0.42, 0.43, 0))
    p.lathe(rounded([(0.012, 0.862), (0.03, 0.872), (0.034, 0.888), (0.034, 0.915), (0.026, 0.93), (0.0165, 0.936), (0.0165, 0.95), (0.0105, 0.953)], 2), "plastic", 16, (x, y, 0), jet)  # the crown the legs hang in
    p.lathe([(0.011, 0.4), (0.0185, 0.403), (0.0195, 0.41), (0.0195, 0.432), (0.0185, 0.438), (0.011, 0.441)], "plastic", 16, (x, y, 0), jet)
    p.lathe([(0.0005, 0.377), (0.008, 0.378), (0.0125, 0.384), (0.0125, 0.394), (0.0106, 0.396)], "rubber", 14, (x, y, 0))
    for i in range(3):
        q = 0.4 + i * 2.094
        out = np.array([math.cos(q), math.sin(q), 0])
        hip, foot = np.array([x, y, 0.893]) + out * 0.036, np.array([x, y, 0.0135]) + out * 0.3
        way = (foot - hip) / np.linalg.norm(foot - hip)
        knee = hip + way * 0.44
        for s in (-1, 1):  # two ears hold it
            c = np.array([x, y, 0.893]) + out * 0.03 + np.cross(up, out) * 0.0125 * s
            with aimed(p, c, np.cross(up, out) * s):
                p.lathe([(0.013, -0.004), (0.013, 0.0022), (0.0115, 0.0036), (0.0045, 0.0038), (0.0042, 0.005), (0.0004, 0.0054)], "plastic", 10, tint=jet)
        p.tube([hip - way * 0.012, hip, knee], [0.0085, 0.0112, 0.0112], "metal", 8, grey, caps=False)
        with aimed(p, knee, way):  # the clamp, its lever pressed shut
            p.lathe([(0.0113, -0.026), (0.0142, -0.024), (0.0148, -0.018), (0.0148, 0.008), (0.0135, 0.0125), (0.0076, 0.0135)], "plastic", 12, tint=jet)
        side = np.cross(way, np.cross(up, out))
        p.tube([knee - way * 0.018 - side * 0.0125, knee - way * 0.012 - side * 0.0185, knee + way * 0.012 - side * 0.0195, knee + way * 0.02 - side * 0.017], [0.003, 0.0048, 0.0048, 0.003], "plastic", 6, dim(jet, 1.6))
        p.tube([knee, foot - way * 0.012], 0.0076, "metal", 8, steel, caps=False)
        with aimed(p, foot, way):
            p.lathe([(0.0078, -0.03), (0.0105, -0.028), (0.0115, -0.012), (0.0145, -0.002), (0.0145, 0.006), (0.011, 0.0112), (0.0004, 0.0128)], "rubber", 12)
        mid = hip + way * 0.4
        a = np.array([x, y, 0.42]) + out * 0.018
        aside = np.cross(up, out)
        for s in (-1, 1):  # its brace: a flat strip on a rivet at either end
            c = [a + aside * 0.0042, mid - out * 0.011 + aside * 0.0042, mid - out * 0.011 - aside * 0.0042, a - aside * 0.0042]
            p.poly([tuple(k + up * 0.001 * s) for k in c][::-s], "metal", dim(steel, 0.8))
    with at(p, (x, y, top), -20):
        p.lathe([(0.0165, -0.04), (0.021, -0.037), (0.0225, -0.028), (0.0225, -0.014), (0.017, -0.01)], "plastic", 20, tint=jet)
        with at(p, (-0.026, 0, -0.002), roll=90):  # the barrel it tilts on
            p.lathe([(0.0004, 0), (0.0135, 0.0008), (0.0155, 0.003), (0.0155, 0.049), (0.0135, 0.0515), (0.0004, 0.0522)], "plastic", 18, tint=jet)
        with at(p, (-0.026, 0, -0.002), roll=-90):  # and the knob that holds it
            p.lathe([(0.006, -0.001), (0.006, 0.007), (0.0135, 0.0085), (0.0145, 0.012), (0.0145, 0.02), (0.012, 0.0235), (0.0004, 0.0245)], "plastic", 14, tint=dim(jet, 1.4))
        pad(p, (-0.033, -0.048, 0.013), (0.033, 0.048, 0.027), 0.005, "plastic", jet, n=1)
        o = raise_(oblong(-0.026, -0.036, 0.026, 0.036, 0.006, 3), 0.0274)
        loops(p, [o, o * (0.94, 0.95, 1) + (0, 0, 0.0026)], "rubber", dim(PLAIN, 0.7), cap=True)
        for k in range(5):  # ribs that keep the camera from turning
            level(p, -0.021, -0.028 + 0.0125 * k, 0.021, -0.0265 + 0.0125 * k, 0.0302, "rubber", dim(PLAIN, 1.5))
        p.lathe([(0.0062, 0.03), (0.0062, 0.0312), (0.0032, 0.0316), (0.0032, 0.0345), (0.0029, 0.035), (0.0032, 0.0355), (0.0029, 0.036), (0.0032, 0.0365), (0.0026, 0.0374), (0.0004, 0.0376)], "chrome", 12, (0, 0.006, 0))
        way = bend([(0.022, 0.03, 0.006), (0.034, 0.06, -0.004), (0.05, 0.14, -0.045), (0.055, 0.17, -0.058)], 3)
        p.tube(way, 0.0042, "metal", 10, steel, caps=False)
        with aimed(p, way[-1], way[-1] - way[-2]):
            grip = [(0.0045, -0.004), (0.0085, 0.0)]
            for k in range(6):
                grip += [(0.0105 + 0.0009 * math.sin(k / 5 * math.pi), 0.004 + 0.0135 * k), (0.0095 + 0.0009 * math.sin(k / 5 * math.pi), 0.0105 + 0.0135 * k)]
            p.lathe([*grip, (0.0098, 0.086), (0.0065, 0.091), (0.0004, 0.092)], "rubber", 12)
