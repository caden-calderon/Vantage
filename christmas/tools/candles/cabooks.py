"""Shelves to the ceiling, painted white, and about two thousand books: read ones. Sets that were bought by the yard stand in line, the rest as hands have put them back: pushed in too far, leaning, one lying across the others. What nobody can
see of a book is not there: tops only below the eyes, sides only where a neighbour is shorter."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from caplan import BAY, CASE, CEIL
from cawalls import TRIM, crown, moulding
from kit import Mesh, Tint, srgb
from prints import SPINES, material, where
from things import at, dim, patch, spine_dye

Rng = np.random.Generator
SHELVES = (0.105, 0.475, 0.815, 1.135, 1.440, 1.735, 2.010)
"""Where the books stand (z): high ones at the bottom, where a child can lift them."""
HEAD = 2.262
"""Underside of the frieze."""
THICK, STILE = 0.020, 0.042
CLOTH = ("#5e2620", "#22364c", "#7c6c4a", "#2f4733", "#8b7d5e", "#3c2c22", "#8e3e2c", "#c2b28a", "#474a55", "#6b5234", "#39505a", "#a08a62", "#54343c", "#d0c4a4", "#1f2b28", "#74452a")
GILT = srgb("#b8923c", "metal")


def book(p: Mesh, w: float, h: float, deep: float, dye: Tint, name: str, *, top: bool, left: float, right: float, back: float = 0.0, bands: int = 0, fine: bool = True, plain: bool = True) -> None:
    """Standing, its left foot at the origin, its spine toward -y, pushed back by `back`. name: one of prints.SPINES, or "" for plain cloth with `bands` of gilt. left, right: from which height on its sides are seen (h: not at all).
    One connected sheet folded round it, laid out flat as it was cut: thousands of loose faces would leave the light no room on its map. Only a printed spine is a piece of its own. plain: from above one tells its boards from its paper."""
    r = min(0.007, w * 0.2)
    n = (4 if w > 0.030 else 3) if fine else 2
    u = np.linspace(0, 1, n)
    y = back + r * (2 * u - 1) ** 2 if fine else np.full(n, back)
    if name:
        v = np.vstack([np.c_[u * w, y, np.full(n, z)] for z in (0.0, h)])
        u0, v0, u1, v1 = where("wares", name, w, h)
        p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], material("wares", name), dye, np.vstack([np.c_[u0 + (u1 - u0) * u, np.full(n, q)] for q in (v0, v1)]), True)
        dye = tuple(c * d * 2 for c, d in zip(spine_dye(name)[:3], dye[:3], strict=True)) + (0.0,)
    pts: list[tuple[float, float, float]] = []
    flat: list[tuple[float, float]] = []
    faces: list[tuple[int, ...]] = []
    inks: list[Tint] = []
    mats: list[str] = []

    def corner(q: tuple[float, float, float], at_: tuple[float, float]) -> int:
        pts.append(q)
        flat.append(at_)
        return len(pts) - 1

    # Up the spine, between its bands
    cuts = [0.0]
    for k in range(bands if not name else 0):
        z = h * (0.20, 0.80, 0.88)[k]
        cuts += [z, z + 0.0024]
    cuts.append(h)
    rows = [[corner((a * w, b, z), (a * w, z)) for a, b in zip(u, y, strict=True)] for z in ((h,) if name else cuts)]
    for j in range(len(rows) - 1):
        for i in range(n - 1):
            faces.append((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
            inks.append(GILT if j % 2 else dye)
            mats.append("metal" if j % 2 else "paper")
    d = deep - back - r
    if top:  # boards and the paper between them
        b = 0.0026
        xs, dyes = ((0.0, b, w - b, w), (dye, (0.80, 0.74, 0.58, 0), dye)) if plain else ((0.0, w), ((0.70, 0.64, 0.50, 0),))
        one = [corner((x, back + r, h), (x, h)) for x in xs]
        two = [corner((x, deep, h), (x, h + d)) for x in xs]
        for i, c in enumerate(dyes):
            faces.append((one[i], one[i + 1], two[i + 1], two[i]))
            inks.append(c)
            mats.append("paper")
    for x, lo, s in ((0.0, left, -1), (w, right, 1)):
        if lo < h - 0.003:
            q = [corner((x, back + r, lo), (x, lo)), corner((x, deep, lo), (x + s * d, lo)), corner((x, deep, h), (x + s * d, h)), corner((x, back + r, h), (x, h))]
            faces.append(tuple(q) if s > 0 else tuple(q[::-1]))
            inks.append(dim(dye, 0.9))
            mats.append("paper")
    if faces:
        # Corners that lie in one place on both the book and its flat sheet are one
        index: dict[tuple[float, ...], int] = {}
        to = [index.setdefault(tuple(round(c, 5) for c in (*q, *t)), len(index)) for q, t in zip(pts, flat, strict=True)]
        keep = list(index)
        patch(p, np.array([k[:3] for k in keep]), [tuple(dict.fromkeys(to[i] for i in f)) for f in faces], mats, inks, smooth=False, uv=np.array([k[3:] for k in keep]))
        for i in range(len(faces)):
            p.smooth[len(p.faces) - len(faces) + i] = i < (len(rows) - 1) * (n - 1)


def row(p: Mesh, wide: float, clear: float, rng: Rng, z: float, *, unread: bool = False, deep: float = 0.21, gap: tuple[float, float] = (9, 9), full: float = 1.0) -> None:
    """One shelf's worth from x 0 on, spines near y 0. clear: room up to the next board; z: how high it stands, for what eyes see of it; gap: kept free, for something else. unread: bought for the look of it, and never opened."""
    x, k = 0.0, 0
    tops = z + clear < 1.62
    order = rng.permutation(len(SPINES))
    items: list[tuple[float, float, float, Tint, str, int, float, float]] = []  # x, w, h, dye, name, bands, back, lean
    most = min(clear - 0.03, 0.30)
    while x < wide * full - 0.015:
        if gap[0] - 0.02 < x < gap[1]:
            x = gap[1]
            continue
        run = 1
        if unread or rng.random() < 0.16:
            run = 9 if unread else int(rng.integers(4, 9))
        w, h = float(rng.uniform(0.017, 0.046)), most * float(rng.uniform(0.70, 1.0))
        dye = dim(srgb(CLOTH[int(rng.integers(len(CLOTH)))], "paper"), float(rng.uniform(0.75, 1.25)))
        name, bands = "", int(rng.integers(0, 4)) if z > 0.4 else 0
        if run == 1 and rng.random() < 0.62:
            pick = [i for i in order if (i < 16) == (w > 0.026)]
            name = SPINES[pick[k % len(pick)]]
            dye = (*np.clip(0.5 * rng.uniform(0.62, 1.05) * np.array([1.04, 1.0, 0.92]) * rng.uniform(0.94, 1.06, 3), 0, 1), 0.0)
        k += 1
        for _ in range(run):
            stop = min(gap[0], wide * full) if x < gap[0] else wide * full
            if x + w > stop:
                x = gap[1] if x < gap[0] and gap[1] < wide else 9
                break
            push = 0.0 if unread else float(abs(rng.normal(0, 0.007))) + (0.02 if rng.random() < 0.07 else 0)
            items.append((x, w - 0.0010, h, dye, name, bands, push, 0.0))
            x += w
            if not unread and run == 1 and rng.random() < 0.035:  # one is out: the next leans over its place
                x += 0.045
                break
    for i, (x0, w, h, dye, name, bands, push, _) in enumerate(items):
        l_ = items[i - 1] if i else None
        r_ = items[i + 1] if i + 1 < len(items) else None
        left = 0.0 if l_ is None and x0 > 0.05 or (l_ is not None and x0 - l_[0] - l_[1] > 0.02) else h if l_ is None else l_[2]
        right = 0.0 if r_ is not None and r_[0] - x0 - w > 0.02 else h if r_ is None and x0 + w > wide - 0.06 else 0.0 if r_ is None else r_[2]
        lean = 0.0
        if l_ is not None and 0.02 < x0 - l_[0] - l_[1] < 0.06:  # over the place of one that is out
            lean = -math.degrees(math.asin(min(0.9, (x0 - l_[0] - l_[1]) / max(min(h, l_[2]), 0.05))))
        with at(p, (x0, 0, 0), roll=lean):
            book(p, w, h, deep, dye, name, top=tops, left=0.0 if lean else left, right=right if not lean else 0.0, back=push, bands=bands, fine=0.42 < z < 2.0, plain=0.42 < z < 1.0)


def lying(p: Mesh, rng: Rng, n: int, w: float = 0.24, d: float = 0.17, tidy: float = 1.0) -> float:
    """A stack of books on their sides, spines toward -y, middle of the lowest at the origin. Gives its height."""
    z = 0.0
    for i in range(n):
        t = float(rng.uniform(0.018, 0.042))
        k = float(rng.uniform(0.82, 1.0)) * (1 - 0.04 * i / max(n, 1))
        dye = dim(srgb(CLOTH[int(rng.integers(len(CLOTH)))], "paper"), float(rng.uniform(0.8, 1.2)))
        a, b = w * k / 2, d * k
        with at(p, (float(rng.normal(0, 0.006 * tidy)), float(rng.normal(0, 0.005 * tidy)), z), float(rng.normal(0, 4.5 * tidy))):
            e, c = 0.003, 0.0024
            for z0, z1 in ((0, c), (t - c, t)):
                p.box((-a, -b / 2, z0), (a, b / 2, z1), "paper", dye, skip="" if i == n - 1 or z0 else "b")
            u = np.linspace(0, 1, 5)
            y = -b / 2 - 0.005 * (1 - (2 * u - 1) ** 2)
            m = len(u)
            v = np.vstack([np.c_[np.full(m, x), y, t * u] for x in (-a, a)])
            p.add(v, [(i_, m + i_, m + i_ + 1, i_ + 1) for i_ in range(m - 1)], "paper", dye, smooth=True)
            p.box((-a + e, -b / 2 + 0.001, c), (a - e, b / 2 - e, t - c), "paper", (0.88, 0.82, 0.66, 0), skip="fbt")
            if rng.random() < 0.7:
                for x in (-a * 0.62, a * 0.62):
                    p.poly([(x - 0.0012, -b / 2 - 0.0056, t * 0.15), (x + 0.0012, -b / 2 - 0.0056, t * 0.15), (x + 0.0012, -b / 2 - 0.0056, t * 0.85), (x - 0.0012, -b / 2 - 0.0056, t * 0.85)], "metal", GILT)
        z += t
    return z


def carcass(p: Mesh, bays: int, wide: float = BAY, deep: float = CASE, *, ends: tuple[bool, bool] = (False, False), back: bool = True, head: float = HEAD, low: float = 0.0) -> None:
    """The joinery of some bays on a wall at y 0, x along it: uprights faced with a flat board, shelves with a bead along their edge, a plinth. ends: whether its outer cheeks are seen. low: how far off the floor it begins."""
    f = -deep
    for i in range(bays + 1):
        x = i * wide
        s = STILE / 2
        x0, x1 = max(0.0, x - s), min(bays * wide, x + s)
        p.bevel_box((x0, f - 0.004, low), (x1, f + 0.018, head), 0.0025, "trim", TRIM)
        for side in (-1, 1):
            if (i == 0 and side < 0 and not ends[0]) or (i == bays and side > 0 and not ends[1]):
                continue
            q = x + side * THICK / 2 if 0 < i < bays else (x + (0 if side < 0 else THICK) if i == 0 else x - (THICK if side < 0 else 0))
            v = [(q, f + 0.016, low), (q, 0, low), (q, 0, head), (q, f + 0.016, head)]
            p.poly(v[::-1] if side < 0 else v, "trim", dim(TRIM, 0.97))
    for i in range(bays):
        a, b = i * wide + STILE / 2 - 0.011, (i + 1) * wide - STILE / 2 + 0.011
        for z in SHELVES:
            p.poly([(a, f + 0.012, z), (b, f + 0.012, z), (b, 0, z), (a, 0, z)], "trim", TRIM)
            prof = ((f + 0.012, z), (f + 0.007, z - 0.002), (f + 0.005, z - 0.008), (f + 0.007, z - 0.014), (f + 0.009, z - THICK))
            v = np.array([(x, y, q) for x in (a, b) for y, q in prof])
            m = len(prof)
            p.add(v, [(k, k + 1, m + k + 1, m + k) for k in range(m - 1)], "trim", TRIM, smooth=True)
            if z > 1.2:
                p.poly([(b, f + 0.009, z - THICK), (a, f + 0.009, z - THICK), (a, 0, z - THICK), (b, 0, z - THICK)], "trim", dim(TRIM, 0.96))
        if back:
            p.poly([(a, -0.004, SHELVES[0]), (b, -0.004, SHELVES[0]), (b, -0.004, head), (a, -0.004, head)], "trim", dim(TRIM, 0.90))
        p.box((a, f + 0.030, low), (b, f + 0.032, SHELVES[0] - THICK), "trim", TRIM, skip="lrbtk")


def cornice(p: Mesh, wide: float, deep: float = CASE, *, e0: int = 0, e1: int = 0, head: float = HEAD) -> None:
    """Over the shelves: a frieze up to the ceiling and the room's crown on it, brought forward with them."""
    with at(p, (0, -deep, 0)):
        p.poly([(0, -0.004, head), (wide, -0.004, head), (wide, -0.004, CEIL), (0, -0.004, CEIL)], "trim", TRIM)
        moulding(p, 0, wide, [(d + 0.004, z) for d, z in crown(CEIL)], "trim", TRIM, e0, e1)
        moulding(p, 0, wide, ((0.004, head - 0.002), (0.012, head), (0.014, head + 0.006), (0.012, head + 0.012), (0.004, head + 0.014)), "trim", TRIM, e0, e1)
    p.poly([(wide, -deep, head), (0, -deep, head), (0, 0, head), (wide, 0, head)], "trim", dim(TRIM, 0.95))


def fill(p: Mesh, bay: int, rng: Rng, *, wide: float = BAY, deep: float = CASE, unread: bool = False, gaps: dict[int, tuple[float, float]] | None = None, skip: Sequence[int] = (), full: dict[int, float] | None = None) -> None:
    """Books into one bay of a carcass, shelf by shelf. gaps: by shelf, what is kept free of them (x from the bay's left upright)."""
    a, b = bay * wide + STILE / 2, (bay + 1) * wide - STILE / 2
    for i, z in enumerate(SHELVES):
        if i in skip:
            continue
        clear = (SHELVES[i + 1] - THICK if i + 1 < len(SHELVES) else HEAD) - z
        with at(p, (a, -deep + 0.045, z + 0.0004)):
            row(p, b - a, clear, rng, z, unread=unread, gap=(gaps or {}).get(i, (9, 9)), full=(full or {}).get(i, 1.0))


__all__ = ["CLOTH", "GILT", "HEAD", "SHELVES", "STILE", "THICK", "book", "carcass", "cornice", "fill", "lying", "row"]
