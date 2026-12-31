"""What lies and hangs in a workshop, near enough to pick up: hammer, spanners, saws, screwdrivers, pliers, a square, a vice, jars of screws, tins, brushes, a cap. Forged, turned and bent shapes, no boxes and no pipes.

A hanging tool hangs from the origin of the frame that is current, down along -z, its back at y 0, its front to -y; what stands or lies does so on z 0. Metres, the kit's axes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import clay
import numpy as np
from kit import PLAIN, Mesh, Tint, Vec, srgb

Array = np.ndarray
STEEL: Tint = (0.44, 0.44, 0.46, 0.0)
DARK: Tint = (0.25, 0.25, 0.27, 0.0)
ASH: Tint = (0.92, 0.68, 0.44, 0.0)


def dim(t: Sequence[float], k: float) -> Tint:
    return (*(min(1.0, v * k) for v in t[:3]), 0.0)


def curve(points: Sequence[Sequence[float]], n: int) -> Array:
    return clay.smooth(points, n)


def loft(m: Mesh, rows: Sequence[tuple[Vec, Vec, Vec, float]], mat: str, tint: Tint | Sequence[Tint] = PLAIN, sides: int = 16, caps: bool = True) -> None:
    """A skin over cross sections: middle, half axis one, half axis two, and how square it is (2 an ellipse, 6 a box with round corners). tint: one, or one for each row."""
    a = np.arange(sides + 1) / sides * 2 * math.pi
    v = []
    for c, u, w, p in rows:
        x, y = np.cos(a), np.sin(a)
        r = (np.abs(x) ** p + np.abs(y) ** p) ** (-1 / p)
        v.append(np.asarray(c, float) + np.outer(x * r, u) + np.outer(y * r, w))
    n, last = sides + 1, len(rows) - 1
    way = np.cross(rows[0][1], rows[0][2]) @ (np.asarray(rows[last][0], float) - np.asarray(rows[0][0], float)) > 0
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(last) for i in range(sides)]
    ink = np.repeat(np.array(tint if np.ndim(tint) == 2 else [tint] * len(rows), float), n, 0)
    size = max(float(np.linalg.norm(q)) for _, *uw, _ in rows for q in uw)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff([c for c, *_ in rows], axis=0), axis=1))]
    uv = np.c_[np.tile(a * size, len(rows)), np.repeat(run, n)]
    m.add(np.vstack(v), faces if way else [f[::-1] for f in faces], mat, ink, uv, smooth=True)
    if caps:
        for j, turn in ((0, -1), (last, 1)):
            m.add(v[j][:-1], [range(sides)[:: turn if way else -turn]], mat, tuple(ink[j * n]))


def plate(m: Mesh, outline: Sequence[tuple[float, float]], thick: float, mat: str, tint: Tint = PLAIN, soft: float = 0.0012, back: bool = False, y: float = 0.0, horseshoe: bool = False) -> None:
    """Cut from a sheet: outline (x, z) counterclockwise from the front; its face at y - thick, its edges broken by `soft`. horseshoe: the second half of the outline runs back along the first, point by point."""
    q = np.asarray(outline, float)
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    d = np.roll(q, -1, 0) - q
    n = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = n + np.roll(n, 1, 0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 0.4)
    k = len(q)
    lay = lambda e, y_: np.c_[(q - n * e)[:, 0], np.full(k, y_), (q - n * e)[:, 1]]
    rows = np.vstack([lay(soft, y - thick), lay(0, y - thick + soft), lay(0, y - soft), lay(soft, y)])
    m.add(rows[:k], [(i, i + 1, k - 2 - i, k - 1 - i) for i in range(k // 2 - 1)] if horseshoe else [range(k)], mat, tint)
    m.add(rows, [(j * k + (i + 1) % k, j * k + i, (j + 1) * k + i, (j + 1) * k + (i + 1) % k) for j in range(3) for i in range(k)], mat, dim(tint, 0.94), smooth=True)
    if back:
        m.add(rows[3 * k :], [range(k)[::-1]], mat, tint)


def flat(points: Sequence[tuple[float, float]], fine: int = 4) -> list[tuple[float, float]]:
    """A closed outline as the hand goes round it: smooth through its points."""
    q = np.asarray(points, float)
    out = []
    for i in range(len(q)):
        a, b, c, d = (q[(i + k) % len(q)] for k in (-1, 0, 1, 2))
        for u in np.arange(fine) / fine:
            out.append(tuple(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u**3)))
    return out


# --- What hangs
def hammer(m: Mesh, long: float = 0.33, k: float = 1.0, hue: Tint = ASH) -> None:
    """A claw hammer, its head up: an ash handle, slim behind the head, full where the hand goes; the face bright from nails, the rest dark from the forge."""
    y, z = -0.018 * k, -0.02 * k
    # Handle: oval, a little bent, darker where it has been held.
    st = [(0.012, 0.0095, 0.0125), (-0.03, 0.0095, 0.0125), (-0.09, 0.0078, 0.0112), (-0.16, 0.0092, 0.0128), (-0.235, 0.0112, 0.0155), (-0.29, 0.0118, 0.0162), (-0.317, 0.0125, 0.0172), (-0.328, 0.0108, 0.0152), (-0.33, 0.006, 0.0085)]
    s = long / 0.33
    loft(m, [((0.0025 * math.sin(q * 9), y, z + q * s), (w * k, 0, 0), (0, d * k, 0), 2.3) for q, d, w in st], "oak", [dim(hue, e) for e in (0.9, 1.0, 1.05, 0.98, 0.8, 0.72, 0.76, 0.8, 0.7)], 14)
    # Head along x: face, neck, a square cheek with the eye in it, then the claw, which parts and curls down.
    at = lambda x, h, w, p, dz=0.0: ((x * k, y, z + dz * k), (0, 0, h * k), (0, w * k, 0), p)
    loft(m, [at(-0.0615, 0.0112, 0.0112, 2), at(-0.0605, 0.0133, 0.0133, 2), at(-0.0585, 0.0142, 0.0142, 2), at(-0.0485, 0.0142, 0.0142, 2), at(-0.045, 0.0128, 0.0128, 2), at(-0.038, 0.0096, 0.0096, 2.2), at(-0.026, 0.0098, 0.0098, 2.8), at(-0.0165, 0.0145, 0.0128, 4.5),
              at(0.0, 0.0158, 0.0138, 5), at(0.016, 0.0145, 0.0134, 4.5), at(0.026, 0.0108, 0.0142, 4)], "metal", [dim(STEEL, 1.35)] * 2 + [dim(STEEL, 0.95)] * 2 + [DARK] * 7, 18)
    m.bevel_box((-0.0078 * k, y - 0.0062 * k, z + 0.012 * k), (0.0078 * k, y + 0.0062 * k, z + 0.0172 * k), 0.0012, "oak", dim(hue, 0.7))  # the end of the handle in the eye, a wedge driven in
    m.box((-0.006 * k, y - 0.0008 * k, z + 0.017 * k), (0.006 * k, y + 0.0008 * k, z + 0.0176 * k), "metal", STEEL, skip="b")
    for s_ in (-1, 1):
        q = curve([(0.022, 0.0, 0.0102, 0.0072), (0.04, 0.0015, 0.0078, 0.0072), (0.058, -0.004, 0.0052, 0.0066), (0.073, -0.0155, 0.0032, 0.0056), (0.081, -0.0285, 0.0011, 0.0045)], 9)
        rows = []
        for i, (x, dz, h, w) in enumerate(q):
            t = q[min(i + 1, 8)][:2] - q[max(i - 1, 0)][:2]
            t /= np.linalg.norm(t)
            apart = 0.0068 + 0.0032 * i / 8
            rows.append(((x * k, y + s_ * apart * k, z + dz * k), (-t[1] * h * k, 0, t[0] * h * k), (0, w * 0.82 * k, 0), 3.2))
        loft(m, rows, "metal", [dim(DARK, 1 + 0.09 * i) for i in range(9)], 10)


def shadow(m: Mesh, outline: Sequence[tuple[float, float]], tint: Tint, out: float = 0.0025) -> None:
    """A tool's own outline painted on the board behind it, as somebody drew who wanted each back in its place."""
    q = np.asarray(outline, float)
    m.poly([(x, -out, z) for x, z in q], "paint", tint)


HAMMER = [(-0.063, -0.004), (-0.063, -0.036), (-0.048, -0.036), (-0.038, -0.03), (-0.018, -0.035), (-0.015, -0.05), (-0.013, -0.11), (-0.016, -0.2), (-0.0185, -0.3), (-0.0185, -0.35), (0.0185, -0.35), (0.0185, -0.3), (0.016, -0.2), (0.013, -0.11),
          (0.015, -0.05), (0.02, -0.035), (0.05, -0.028), (0.078, -0.05), (0.083, -0.047), (0.071, -0.022), (0.05, -0.008), (0.02, -0.004), (0.008, 0.0), (-0.012, 0.0), (-0.03, -0.01), (-0.045, -0.004)]
"""The hammer above from the front."""


def spanner(m: Mesh, long: float, size: float) -> None:
    """Open at its upper end, a ring at the lower one, both a little turned as such are; hangs by the jaw."""
    r, neck, t = size * 1.12, size * 0.44, size * 0.42
    c = np.array((0.0, -r))
    turn = math.radians(15)
    gap = size * 0.52
    n = 18
    round_ = [(r * 1.02 * math.cos(a), r * math.sin(a)) for a in np.linspace(math.radians(62), math.radians(-242), n)]  # round the head from one lip to the other
    mouth = np.array([(gap, r * 0.84), (gap, -r * 0.02), (gap * 0.72, -r * 0.2), (0, -r * 0.27), (-gap * 0.72, -r * 0.2), (-gap, -r * 0.02), (-gap, r * 0.84)])  # and the flats it grips with
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mouth, axis=0), axis=1))]
    where = np.linspace(0, run[-1], n)
    jaw = [*round_, *reversed([(float(np.interp(w, run, mouth[:, 0])), float(np.interp(w, run, mouth[:, 1]))) for w in where])]
    rot = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    plate(m, [tuple(rot @ q + c) for q in jaw], t * 1.2, "chrome", STEEL, t * 0.1, y=-0.004, horseshoe=True)
    # The shank: an I in section, thinner than the heads, running out into both.
    z0, z1 = -r * 1.75, -long + size * 1.05
    zs = np.array([z0, z0 - size * 0.5, z0 - size * 1.3, (z0 + z1) / 2, z1 + size * 1.3, z1 + size * 0.5, z1])
    wide = neck * np.array([1.75, 1.18, 0.98, 0.92, 0.98, 1.15, 1.6])
    y = -0.004 - t * 0.6
    loft(m, [((0, y, z), (w, 0, 0), (0, t * 0.46, 0), 3.4) for z, w in zip(zs, wide)], "chrome", STEEL, 10, caps=False)
    m.box((-neck * 0.5, y - t * 0.475, z1 + size * 1.5), (neck * 0.5, y - t * 0.45, z0 - size * 1.5), "chrome", dim(STEEL, 0.6), skip="k")
    # The ring, twelve points inside.
    n = 20
    a = np.arange(n + 1) / n * 2 * math.pi
    ro, ri = size * 0.98, size * (0.6 + 0.045 * (np.arange(n + 1) % 2))
    rows = [(np.full(n + 1, ro * 0.9), -t * 0.62), (np.full(n + 1, ro), -t * 0.4), (np.full(n + 1, ro), t * 0.4), (np.full(n + 1, ro * 0.9), t * 0.62)]
    ring = [(ri, t * 0.62), (ri, -t * 0.62), (np.full(n + 1, ro * 0.9), -t * 0.62)]
    m.push((0, y, -long + size * 0.1), pitch=7)
    for part, smooth in ((rows, True), (ring, False)):
        v = np.vstack([np.c_[q * np.cos(a), np.full(n + 1, h), q * np.sin(a)] for q, h in part])
        k = n + 1
        m.add(v, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(part) - 1) for i in range(n)], "chrome", STEEL if smooth else dim(STEEL, 0.85), smooth=smooth)
    m.pop()


def saw(m: Mesh, long: float = 0.5, hue: Tint = (0.72, 0.42, 0.28, 0)) -> None:
    """A hand saw on its side, handle to the right, teeth down: a blade that narrows, waisted along its back, a handle of beech with an opening for four fingers, three brass screws."""
    x1, x0 = -0.045, -long
    n = 52
    heel, toe = np.array((x1, -0.118)), np.array((x0, -0.062))
    edge = [heel + (toe - heel) * i / n for i in range(n + 1)]
    teeth = [q for i in range(n) for q in (edge[i], edge[i] + (toe - heel) / n * 0.85 - (0, 0.0045))]
    back = curve([(x0, -0.022), (x0 + 0.04, -0.016), ((x0 + x1) / 2, -0.017), (x1, -0.006)], 8)
    line = [*teeth, tuple(toe), *map(tuple, back)]
    m.poly([(x, -0.0135, z) for x, z in line[::-1]], "chrome", dim(STEEL, 0.95))
    m.poly([(x, -0.0125, z) for x, z in line], "chrome", dim(STEEL, 0.7))
    # The handle: a closed loop of wood, oval in section, with a horn above and below.
    grip = [(-0.062, -0.022, 0.0165), (-0.022, -0.0, 0.0145), (0.026, 0.004, 0.0125), (0.056, -0.018, 0.013), (0.0535, -0.052, 0.0145), (0.061, -0.088, 0.015), (0.05, -0.122, 0.0135), (0.012, -0.132, 0.0135), (-0.03, -0.128, 0.015), (-0.06, -0.106, 0.0175), (-0.067, -0.064, 0.021)]
    q = curve([*grip, grip[0]], 34)
    q[-1] = q[0]
    rows = []
    for i in range(len(q)):
        d = q[(i + 1) % (len(q) - 1)][:2] - q[i - 1 if i else -2][:2]
        d /= np.linalg.norm(d)
        rows.append(((q[i][0], -0.013, q[i][1]), (-d[1] * q[i][2], 0, d[0] * q[i][2]), (0, 0.0115, 0), 2.7))
    loft(m, rows, "oak", hue, 12, caps=False)
    for (x, z), (hx, hz) in (((0.043, -0.003), (0.0665, 0.0085)), ((0.047, -0.125), (0.0665, -0.1375))):  # horns
        loft(m, [((x, -0.013, z), (0.011, 0, 0), (0, 0.0105, 0), 2.4), (((x + hx) / 2, -0.013, (z + hz) / 2), (0.0085, 0, 0.002), (0, 0.009, 0), 2.2), ((hx, -0.013, hz), (0.0062, 0, 0.002), (0, 0.0072, 0), 2), ((hx + 0.003, -0.013, hz + 0.002 * np.sign(hz - z)), (0.002, 0, 0.0006), (0, 0.003, 0), 2)], "oak", dim(hue, 0.95), 10)
    plate(m, flat([(-0.088, -0.028), (-0.07, -0.02), (-0.052, -0.034), (-0.05, -0.066), (-0.054, -0.1), (-0.078, -0.113), (-0.09, -0.102), (-0.082, -0.066)]), 0.0215, "oak", hue, 0.003, y=-0.0025)
    for x, z in ((-0.074, -0.042), (-0.072, -0.068), (-0.075, -0.094)):
        m.push((x, -0.024, z), pitch=90)
        m.lathe([(0.0062, -0.0005), (0.0062, 0.0008), (0.005, 0.0016), (0.0004, 0.0019)], "chrome", 14, tint=srgb("#a87c34", "chrome"))
        m.box((-0.0052, -0.0005, 0.0012), (0.0052, 0.0005, 0.002), "chrome", dim(srgb("#a87c34", "chrome"), 0.3), skip="b")
        m.pop()


def screwdriver(m: Mesh, dye: str, handle: float = 0.095, shaft: float = 0.1, cross: bool = False, k: float = 1.0) -> None:
    """Hangs point down from its handle: clear cellulose with six flutes, a round end, a collar, a blade ground flat or to a cross."""
    y, tint = -0.0165 * k, srgb(dye, "plastic")
    n = 18
    a = np.arange(n + 1) / n * 2 * math.pi
    prof = [(0.0004, 0.0, 0), (0.006, -0.001, 0), (0.0112, -0.0045, 0), (0.0136, -0.011, 0), (0.0138, -0.016, 0.3), (0.014, -0.021, 1), (0.014, -handle * 0.72, 1), (0.0128, -handle * 0.8, 0.4), (0.0098, -handle * 0.86, 0), (0.0104, -handle * 0.93, 0), (0.0088, -handle * 0.985, 0), (0.0045, -handle, 0)]
    flute = 0.5 - 0.5 * np.cos(6 * a)
    v = np.vstack([np.c_[(r - 0.0024 * f * flute) * k * np.cos(a), y + (r - 0.0024 * f * flute) * k * np.sin(a), np.full(n + 1, z * k)] for r, z, f in prof])
    ink = np.vstack([np.outer(1.08 - 0.42 * f * flute, tint[:3]) for *_, f in prof])
    j_ = n + 1
    m.add(v, [(j * j_ + i, (j + 1) * j_ + i, (j + 1) * j_ + i + 1, j * j_ + i + 1) for j in range(len(prof) - 1) for i in range(n)], "plastic", np.c_[np.clip(ink, 0, 1), np.zeros(len(ink))], smooth=True)
    z0, z1, r = -handle * k, -(handle + shaft) * k, 0.0031 * k
    m.tube([(0, y, z0 + 0.002), (0, y, z1 + 0.012 * k)], r, "chrome", 10, STEEL, caps=False)
    if cross:
        loft(m, [((0, y, z1 + 0.012 * k), (r, 0, 0), (0, r, 0), 2), ((0, y, z1 + 0.006 * k), (r * 0.8, 0, 0), (0, r * 0.8, 0), 1.1), ((0, y, z1), (r * 0.25, 0, 0), (0, r * 0.25, 0), 1.0)], "chrome", dim(STEEL, 0.7), 8)
    else:
        loft(m, [((0, y, z1 + 0.012 * k), (r, 0, 0), (0, r, 0), 2), ((0, y, z1 + 0.006 * k), (r * 1.5, 0, 0), (0, r * 0.55, 0), 4), ((0, y, z1), (r * 1.35, 0, 0), (0, r * 0.18, 0), 6)], "chrome", dim(STEEL, 0.8), 12)


def pliers(m: Mesh, long: float = 0.19, dye: str = "#a82820", nose: float = 0.0) -> None:
    """Hanging over a peg by their joint, a little open; handles dipped in red rubber. nose: how much longer the jaws are drawn out."""
    y, k = -0.014, long / 0.19
    grip = srgb(dye, "plastic")
    top = -0.002
    for s in (-1, 1):
        jaw = [((s * 0.0032 * k, y, top), (0.0026 * k, 0, 0), (0, 0.0042, 0), 3.2), ((s * 0.0052 * k, y, top - (0.012 + nose) * k), (0.0046 * k, 0, 0), (0, 0.0055, 0), 3.4), ((s * 0.0072 * k, y, top - (0.03 + nose) * k), (0.0072 * k, 0, 0), (0, 0.0062, 0), 3.2),
               ((s * 0.003 * k, y - s * 0.0018, top - (0.048 + nose) * k), (0.0105 * k, 0, 0), (0, 0.0045, 0), 2.6), ((-s * 0.006 * k, y - s * 0.0018, top - (0.064 + nose) * k), (0.0068 * k, 0, 0), (0, 0.0045, 0), 2.6)]
        loft(m, jaw, "metal", [dim(STEEL, e) for e in (1.1, 1.0, 0.8, 0.75, 0.7)], 12)
        q = curve([(-s * 0.006, -(0.062 + nose), 0.0056), (-s * 0.0165, -(0.09 + nose), 0.0068), (-s * 0.0235, -(0.125 + nose), 0.0076), (-s * 0.0215, -(0.165 + nose), 0.0074), (-s * 0.0225, -(0.188 + nose), 0.0066)], 12)
        rows = [((x * k, y, top + z * k), (r * k, 0, 0), (0, r * 0.95 * k, 0), 2.2) for x, z, r in q]
        x, z, r = q[-1]
        rows += [((x * k, y, top + (z - 0.004) * k), (r * 0.72 * k, 0, 0), (0, r * 0.7 * k, 0), 2), ((x * k, y, top + (z - 0.0055) * k), (r * 0.2 * k, 0, 0), (0, r * 0.2 * k, 0), 2)]
        loft(m, rows, "plastic", [dim(grip, 0.85)] + [grip] * (len(rows) - 1), 12)
    m.push((0, y - 0.006, top - (0.048 + nose) * k), pitch=90)
    m.lathe([(0.0062 * k, -0.002), (0.0062 * k, 0.0006), (0.005 * k, 0.0014), (0.0004, 0.0016)], "metal", 16, tint=dim(STEEL, 1.1))
    m.pop()


def square(m: Mesh, blade: float = 0.22, stock: float = 0.13) -> None:
    """A try square: the stock down, the blade to the right, inches along it, three rivets."""
    plate(m, [(-0.014, 0.0), (0.014, 0.0), (0.014, -stock), (0.01, -stock - 0.006), (-0.01, -stock - 0.006), (-0.014, -stock)], 0.016, "walnut", PLAIN, 0.0022, y=-0.003)
    m.box((0.013, -0.0115, -0.04), (blade, -0.0098, -0.002), "chrome", dim(STEEL, 1.05))
    m.box((0.0125, -0.0195, -stock - 0.0055), (0.0146, -0.0025, 0.0), "chrome", srgb("#a87c34", "chrome"), skip="l")
    for i in range(int((blade - 0.02) / 0.00635)):
        x, long = 0.019 + 0.00635 * i, 0.011 if i % 4 == 0 else 0.0065 if i % 2 == 0 else 0.0042
        m.poly([(x, -0.0117, -0.0025 - long), (x + 0.0006, -0.0117, -0.0025 - long), (x + 0.0006, -0.0117, -0.0025), (x, -0.0117, -0.0025)], "paint", (0.05, 0.05, 0.05, 0))
    for z in (-0.02, -0.03, -0.012):
        m.push((0.004 * (-1) ** round(z * 100), -0.019, z), pitch=90)
        m.lathe([(0.0024, 0), (0.0022, 0.0004), (0.0003, 0.0005)], "chrome", 10, tint=srgb("#a87c34", "chrome"))
        m.pop()


def peg(m: Mesh, x: float = 0.0, z: float = 0.0, out: float = 0.04) -> None:
    """The bent wire a tool hangs by, out of a hole in the board."""
    m.tube([(x, 0.002, z), (x, -out * 0.82, z), (x, -out * 0.96, z + 0.003), (x, -out, z + 0.012)], 0.0021, "chrome", 6, STEEL)


# --- What stands on the bench
def vice(m: Mesh, dye: str = "#2f4a5a") -> None:
    """Bolted to the edge of a bench whose front is at y 0: a base, the fixed jaw with its anvil, the loose one before it on a square slide, the screw between them and a bar through the screw with a knob at either end."""
    t = srgb(dye, "metal")
    bright = dim(STEEL, 1.1)
    zs = ((0.0, 0.062, 0.058), (0.012, 0.062, 0.058), (0.018, 0.046, 0.044), (0.04, 0.04, 0.04), (0.055, 0.046, 0.05))
    loft(m, [((0, 0.075, z), (a, 0, 0), (0, b, 0), 3.4) for z, a, b in zs], "metal", t, 20)
    for x in (-0.05, 0.05):
        for y in (0.032, 0.118):
            m.lathe([(0.0075, 0.012), (0.0075, 0.0175), (0.0045, 0.018), (0.004, 0.022), (0.0003, 0.0222)], "metal", 6, (x, y, 0), DARK)
    # Fixed jaw and its anvil behind
    loft(m, [((0, y, z), (a, 0, 0), (0, 0, h), 4.5) for y, z, a, h in ((0.03, 0.088, 0.05, 0.033), (0.034, 0.088, 0.054, 0.037), (0.052, 0.086, 0.054, 0.035), (0.066, 0.079, 0.04, 0.026), (0.12, 0.081, 0.034, 0.022), (0.132, 0.082, 0.031, 0.019))], "metal", t, 20)
    m.bevel_box((-0.052, 0.022, 0.092), (0.052, 0.031, 0.124), 0.0014, "metal", bright)
    # Loose jaw, on its slide
    loft(m, [((0, y, z), (a, 0, 0), (0, 0, h), 4.5) for y, z, a, h in ((-0.066, 0.066, 0.026, 0.02), (-0.058, 0.07, 0.034, 0.028), (-0.034, 0.084, 0.05, 0.034), (-0.016, 0.088, 0.054, 0.037), (-0.0125, 0.088, 0.05, 0.034))], "metal", t, 20)
    m.bevel_box((-0.052, -0.0125, 0.092), (0.052, -0.0035, 0.124), 0.0014, "metal", bright)
    m.bevel_box((-0.018, -0.015, 0.05), (0.018, 0.035, 0.074), 0.002, "metal", dim(t, 0.8))
    # The screw's head and its bar, let down on one side
    m.push((0, -0.066, 0.064), pitch=90)
    m.lathe([(0.0115, -0.002), (0.0115, 0.03), (0.0145, 0.032), (0.0155, 0.036), (0.0155, 0.048), (0.0135, 0.053), (0.006, 0.056), (0.0003, 0.0565)], "metal", 18, tint=STEEL)
    m.pop()
    m.push((0, -0.108, 0.064), roll=62)
    m.tube([(0, 0, -0.045), (0, 0, 0.085)], 0.0046, "chrome", 12, STEEL, caps=False)
    for z in (-0.045, 0.085):
        m.lathe([(0.0004, -0.0085), (0.0055, -0.0065), (0.0078, 0.0), (0.0055, 0.0065), (0.0004, 0.0085)], "chrome", 14, (0, 0, z), STEEL)
    m.pop()


def jar(m: Mesh, k: float, of: str, lid: str, full: float, seed: int, hung: bool = True) -> None:
    """A baby food jar of screws, nails or washers, screwed by its lid to the underside of a shelf at z 0 (hung), or standing. Glass is told by its rims and by what is in it."""
    rng = np.random.default_rng(seed)
    m.push((0, 0, -0.078 * k if hung else 0), scale=k)
    metal = {"brass": srgb("#a8823c", "chrome"), "steel": dim(STEEL, 0.75), "rust": srgb("#6a4632", "metal")}[of]
    n, r = 14, 0.029
    h = 0.008 + 0.046 * full
    a = np.arange(n + 1) / n * 2 * math.pi
    top = h + 0.004 * np.sin(a * 2 + seed) + 0.002 * np.sin(a * 5 + 2 * seed)
    # What is in it, seen through the glass: a dark bulk with some of them lying against the side and on top.
    v = np.vstack([np.c_[q * np.cos(a), q * np.sin(a), z] for q, z in ((0.024, np.full(n + 1, 0.002)), (r, np.full(n + 1, 0.007)), (r, top), (0.4 * r, top + 0.004), (0.0003, top + 0.005))])
    m.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)], "metal", dim(metal, 0.32), smooth=True)
    for i in range(8):
        q, z, tilt = -math.pi / 2 + rng.uniform(-1.5, 1.5), float(rng.uniform(0.012, max(0.014, h - 0.004))), float(rng.uniform(-80, 80))
        m.push((r * 1.005 * math.cos(q), r * 1.005 * math.sin(q), z), yaw=math.degrees(q) + 90, roll=tilt)
        m.tube([(0, 0, -0.007), (0, 0, 0.0045), (0, 0, 0.0065)], [0.0007, 0.0013, 0.0027], "chrome" if of != "rust" else "metal", 4, dim(metal, float(rng.uniform(0.7, 1.2))))
        m.pop()
    # Glass: heel, shoulder and thread catch the light, the side only here and there
    shine = (0.52, 0.55, 0.55, 0)
    m.lathe([(0.0255, 0.0), (0.0305, 0.0012), (0.032, 0.0045)], "chrome", n, tint=dim(shine, 0.7))
    m.lathe([(0.032, 0.0555), (0.0315, 0.0585), (0.028, 0.063)], "chrome", n, tint=shine)
    for q, wide in ((-2.2, 0.16), (-1.95, 0.05), (-0.75, 0.09)):
        t = np.linspace(q, q + wide, 3)
        m.add(np.vstack([np.c_[0.0322 * np.cos(t), 0.0322 * np.sin(t), np.full(3, z)] for z in (0.0045, 0.0555)]), [(0, 1, 4, 3), (1, 2, 5, 4)], "chrome", dim(shine, 0.8), smooth=True)
    grip = 0.0004 * (np.arange(29) % 2)
    b = np.arange(29) / 28 * 2 * math.pi
    hue = srgb(lid, "paint")
    rows = [(0.0288, 0.0625), (0.0314, 0.064), (0.0314, 0.0745), (0.0302, 0.0772), (0.0004, 0.078)]
    m.add(np.vstack([np.c_[(q + (grip if 0 < j < 3 else 0)) * np.cos(b), (q + (grip if 0 < j < 3 else 0)) * np.sin(b), np.full(29, z)] for j, (q, z) in enumerate(rows)]), [(j * 29 + i, j * 29 + i + 1, (j + 1) * 29 + i + 1, (j + 1) * 29 + i) for j in range(4) for i in range(28)], "paint", hue, smooth=True)
    m.pop()


def tin(m: Mesh, r: float, h: float, dye: str, paint: Tint | None = None, lid: bool = True, label: str = "", handle: float | None = None) -> None:
    """A paint tin: seamed below, a deep rim above, its lid pressed in or off and paint standing in it; what ran down its side. handle: the angle its wire has fallen to, degrees from upright."""
    n = 22
    base = srgb(dye, "metal")
    # One skin from foot to rim, each stuff ending where the next begins: label over metal and band over label, a quarter of a millimetre apart, flickered.
    steel, own, band = dim(STEEL, 1.2), srgb(label or dye, "paper"), srgb("#d8d0bc" if label != "#d8d0bc" else "#8a2a24", "paper")
    m.lathe([(r * 0.97, 0.0), (r * 1.02, 0.0035), (r, 0.005), (r, 0.012)], "metal", n, tint=steel)
    m.lathe([(r, 0.012), (r, h * 0.36)], "paper", n, tint=own)
    m.lathe([(r, h * 0.36), (r, h * 0.64)], "paper", n, tint=band)
    m.lathe([(r, h * 0.64), (r, h - 0.013)], "paper", n, tint=own)
    m.lathe([(r, h - 0.013), (r, h - 0.006), (r * 1.02, h - 0.0045), (r * 0.99, h)], "metal", n, tint=steel)
    if lid:
        m.lathe([(r * 0.99, h), (r * 0.9, h - 0.0008), (r * 0.885, h - 0.004), (r * 0.8, h - 0.0044), (r * 0.79, h - 0.0028), (0.0004, h - 0.0028)], "metal", n, tint=base)
    else:
        m.lathe([(r * 0.99, h), (r * 0.86, h - 0.0008), (r * 0.855, h - 0.005), (r * 0.965, h - 0.0055), (r * 0.965, h - 0.03)], "metal", n, tint=dim(STEEL, 1.1))
        m.lathe([(r * 0.965, h - 0.026), (r * 0.94, h - 0.028), (0.0004, h - 0.028)], "car", n, tint=paint or base)
    if paint:  # it was poured, and ran
        for q, drop, w in ((-1.9, 0.75, 0.0052), (-1.72, 0.4, 0.0036), (-1.1, 0.22, 0.003)):
            z = h - 0.001 - np.array([-0.0015, 0.004, drop * h * 0.5, drop * h * 0.92, drop * h])
            m.tube(np.c_[np.full(5, r * 1.012 * math.cos(q)), np.full(5, r * 1.012 * math.sin(q)), z], [w * 0.7, w * 0.6, w * 0.42, w * 0.62, w * 0.2], "car", 8, paint, caps=False)
    if handle is not None:
        t = np.linspace(0, math.pi, 15)
        m.push((0, 0, h * 0.86), pitch=handle)
        m.tube(np.c_[r * 1.05 * np.cos(t), 0 * t, r * 1.12 * np.sin(t)], 0.0014, "chrome", 6, STEEL, caps=False)
        m.pop()
        for s in (-1, 1):
            m.push((s * r, 0, h * 0.86), roll=90 * s)
            m.lathe([(0.0075, 0), (0.007, 0.002), (0.0025, 0.0032), (0.0003, 0.0034)], "metal", 12, tint=STEEL)
            m.pop()


def brush(m: Mesh, wide: float = 0.05, dye: str = "#c89a5a", hair: str = "#2c2018", wet: Tint | None = None, k: float = 1.0, stuck: bool = False) -> None:
    """A paint brush lying along x, its bristles to the right, its middle at the ferrule, its underside on z 0. stuck: only the handle, the rest stands in a can."""
    wood = srgb(dye)
    w = wide / 2
    z = 0.0085
    rows = [((x, 0, z), (0, a, 0), (0, 0, b), 2.5) for x, a, b in ((-0.155, 0.0045, 0.003), (-0.152, 0.0085, 0.005), (-0.138, 0.0108, 0.0062), (-0.112, 0.0098, 0.0062), (-0.078, 0.0072, 0.0064), (-0.05, 0.0098, 0.0072), (-0.03, w * 0.72, 0.0078), (-0.016, w * 0.95, 0.0078))]
    m.push(scale=k)
    loft(m, rows[: 7 if stuck else 8], "paint", wood, 12 if stuck else 16)
    if stuck:
        m.pop()
        return
    loft(m, [((x, 0, z), (0, a, 0), (0, 0, 0.0084), 5) for x, a in ((-0.018, w), (-0.016, w * 1.02), (0.012, w * 1.02), (0.014, w))], "chrome", dim(STEEL, 1.1), 20)
    for x in (-0.012, 0.008):
        loft(m, [((x + e, 0, z), (0, w * f, 0), (0, 0, 0.0084 * f), 5) for e, f in ((-0.0012, 1.02), (0.0, 1.05), (0.0012, 1.02))], "chrome", STEEL, 20, caps=False)
    # Bristles: many strands to a comb, worn to a slant
    n = 33
    u = np.linspace(-1, 1, n)
    jag = np.where(np.arange(n) % 2, 0.0, 0.0035) + 0.0012 * np.sin(np.arange(n) * 2.4)
    lines = [(0.013, 0.98, 0.0074), (0.034, 1.04, 0.0066), (0.052, 1.02, 0.0034), (0.058, 0.97, 0.0006)]
    bristle, tip = srgb(hair, "wool"), wet or srgb(hair, "wool")
    for s in (1, -1):
        v = np.vstack([np.c_[x - (jag + 0.003 * u) * (i == 3), u * w * a, np.full(n, z) + s * b * np.clip(1 - u**8, 0, 1) - 0.002 * (i / 3) ** 2] for i, (x, a, b) in enumerate(lines)])
        streak = 1 + 0.16 * (np.arange(n) % 2) - 0.1 * np.sin(np.arange(n) * 1.7)
        ink = np.vstack([np.outer(streak, tip[:3] if wet and i > 0 else bristle[:3]) for i in range(4)])
        f = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(3) for i in range(n - 1)]
        m.add(v, f if s > 0 else [q[::-1] for q in f], "car" if wet else "wool", np.c_[np.clip(ink, 0, 1), np.zeros(len(ink))], smooth=True)
    m.pop()


def cap(m: Mesh, dye: str = "#5a5648") -> None:
    """A flat cap put down as it came off his head: its crown sunk to one side and drawn forward over a stiff peak, a button on top. Peak to -y."""
    n = 32
    a = np.arange(n + 1) / n * 2 * math.pi
    tint = srgb(dye, "wool")
    ahead = np.clip(-np.sin(a), 0, 1)
    rows = []
    for r, z, sag in ((0.098, 0.002, 0.0), (0.103, 0.014, 0.0), (0.121, 0.036, 0.5), (0.125, 0.05, 1.0), (0.108, 0.064, 1.0), (0.07, 0.072, 0.8), (0.03, 0.0725, 0.5), (0.0004, 0.072, 0.4)):
        pinch = 1 + 0.018 * np.sin(8 * a) * (r > 0.05) + 0.02 * np.sin(3 * a + 1)
        rows.append(np.c_[r * 0.94 * pinch * np.cos(a), r * 1.08 * pinch * np.sin(a) - 0.024 * sag * ahead, z - sag * (0.026 * ahead + 0.01 * np.sin(a + 2.6)) + 0.002 * np.sin(5 * a + 30 * r)])
    shade = np.repeat((0.55, 0.7, 0.85, 1.0, 1.05, 1.0, 0.95, 0.9), n + 1)
    m.add(np.vstack(rows), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(7) for i in range(n)], "wool", np.c_[np.outer(shade, tint[:3]), np.zeros(len(shade))], smooth=True)
    m.lathe([(0.0095, 0.0), (0.009, 0.003), (0.0045, 0.0055), (0.0003, 0.006)], "wool", 12, (0, 0, 0.0715), dim(tint, 0.85))

    def peak(u: Array, v: Array) -> Array:
        t = math.pi * (1.16 + 0.68 * u)
        r = 0.098 + 0.05 * v * np.sin(np.pi * np.clip(u, 0.001, 0.999)) ** 0.6
        return np.c_[r * 0.94 * np.cos(t), r * 1.08 * np.sin(t), 0.013 - 0.011 * v**1.5 + 0.004 * (2 * u - 1) ** 2 * 0]
    m.grid(lambda u, v: peak(1 - u, v) + (0, 0, 0.0028), 18, 5, "wool", dim(tint, 0.95))
    m.grid(lambda u, v: peak(u, v), 18, 5, "wool", dim(tint, 0.6))
    q = np.linspace(0, 1, 19)
    m.tube(peak(q, np.ones(19)) + (0, 0, 0.0014), 0.0022, "wool", 7, dim(tint, 0.8))


def bulb(m: Mesh, much: float = 0.95, r: float = 0.03) -> None:
    """A pear bulb hanging from the origin, socket and all."""
    prof = [(0.43, -1.0), (0.45, -1.2), (0.55, -1.5), (0.76, -1.9), (0.93, -2.3), (1.0, -2.65), (0.94, -3.02), (0.7, -3.4), (0.36, -3.64), (0.0004, -3.7)]
    hot = np.array([0.4, 0.45, 0.6, 0.8, 0.95, 1.0, 1.0, 0.95, 0.9, 0.85])
    n = 21
    a = np.arange(n) / (n - 1) * 2 * math.pi
    v = np.vstack([np.c_[q * r * np.cos(a), q * r * np.sin(a), np.full(n, z * r)] for q, z in prof])
    m.add(v, [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(len(prof) - 1) for i in range(n - 1)], "lit", np.vstack([np.tile((1.0, 0.36 + 0.2 * h, 0.06 + 0.16 * h, much * h), (n, 1)) for h in hot]), smooth=True)
    m.lathe([(0.52 * r, -1.02 * r), (0.6 * r, -0.95 * r), (0.62 * r, -0.2 * r), (0.4 * r, 0.0), (0.0004, 0.02 * r)], "metal", 16, tint=srgb("#8a6a34", "metal"))
