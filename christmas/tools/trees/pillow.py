"""The snow a bough bears after a night of snowfall: a round load along its stem and one along every twig, fat toward the tip, that lies on the line it lies on and not on a sheet; and the dark skirt of
needles under each, which hangs to both sides and keeps one from seeing through."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from heap import UP, Heap, lumps, unit

SECTION = {
    6: ((-1.0, -0.30), (-0.93, 0.32), (-0.42, 0.93), (0.42, 0.93), (0.93, 0.32), (1.0, -0.30)),
    5: ((-1.0, -0.28), (-0.80, 0.55), (0.0, 1.0), (0.80, 0.55), (1.0, -0.28)),
    4: ((-1.0, -0.2), (-0.46, 0.88), (0.46, 0.88), (1.0, -0.2)),
    3: ((-1.0, -0.15), (0.0, 1.0), (1.0, -0.15)),
}
"""Across a load: how far to the side, against half its width, and how high, against its height. It bulges over its foot, and the foot is tucked in below."""


def frame(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Along, to the side (level) and up from a line of points."""
    d = unit(np.gradient(p, axis=0))
    flat = d * [1, 1, 0]
    # What hangs straight down has no side of its own: it keeps that of the whole line.
    flat = flat + 0.35 * unit((p[-1] - p[0]) * [1, 1, 0] + 1e-9)
    side = unit(np.cross(flat, UP))
    return d, side, unit(np.cross(side, d))


def load(h: Heap, p: np.ndarray, wide: np.ndarray, tall: np.ndarray, across: int, seed: int, crumbs: bool = True, uneven: float = 1.0, level: float = 0.5, sag: float = 0.0, closed: bool = False) -> None:
    """One load along the points p (rings, 3): half its width and its height at each, 0 at both ends. crumbs: whether the page breaks its foot into grains. level: no normal of it lies flatter than this:
    on what is upright the page draws streaks, as wind drives them into bark. sag: how far its sides hang, against half its width: what lies along a bough lies on its twigs too, and they droop.
    closed: with an underside, for what lies on thin wood and is seen from below."""
    n = len(p)
    _, side, up = frame(p)
    p = p + side * (uneven * 0.3 * wide * lumps(p, 0.45, seed + 7))[:, None]
    cut = np.array(SECTION[across])
    much = 1 + uneven * (0.24 * lumps(p, 0.30, seed) + 0.14 * lumps(p, 0.15, seed + 9))
    lean = uneven * 0.16 * lumps(p, 0.38, seed + 1)
    w, z = (wide * much)[:, None], (tall * (1 + uneven * 0.25 * lumps(p, 0.2, seed + 2)))[:, None]
    # Snow stands up from the ground more than from its twig, and its sides sag to where it is steep.
    stand = unit(up * 0.45 + UP * 0.55)
    u, v = cut[:, 0][None], cut[:, 1][None]
    q = p[:, None] + side[:, None] * (w * (u + lean[:, None] * (v > 0.5)))[..., None] + stand[:, None] * (z * v)[..., None]
    q = q + (0.16 * w * lumps(q.reshape(-1, 3), 0.13, seed + 3).reshape(n, across) * uneven * (v > 0))[..., None] * stand[:, None]
    q = q - UP * (sag * w * np.abs(u) ** 1.6)[..., None]
    # The two ends are one corner each.
    k = np.arange(1, n - 1)
    row = q[k].reshape(-1, 3)
    first, last = len(row), len(row) + 1
    corners = np.vstack([row, q[0].mean(0), q[-1].mean(0)])
    at = lambda i, j: (i * across + j).ravel()
    i, j = np.meshgrid(np.arange(n - 3), np.arange(across - 1), indexing="ij")
    odd = ((i + j) % 2).ravel().astype(bool)[:, None]
    a, b, c, e = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
    f = np.concatenate([np.where(odd, np.stack([a, b, c], -1), np.stack([a, b, e], -1)), np.where(odd, np.stack([a, c, e], -1), np.stack([b, c, e], -1))]) if n > 3 else np.zeros((0, 3), int)
    j = np.arange(across - 1)
    f = np.vstack([f, np.stack([np.full(across - 1, first), j, j + 1], -1), np.stack([np.full(across - 1, last), j + 1 + (n - 3) * across, j + (n - 3) * across], -1)])
    if closed:
        i = np.arange(n - 3) * across
        under = [np.stack([i, i + across - 1, i + across], -1), np.stack([i + across - 1, i + 2 * across - 1, i + across], -1), np.array([(first, across - 1, 0), (last, (n - 3) * across, (n - 2) * across - 1)])]
    g = np.cross(corners[f[:, 1]] - corners[f[:, 0]], corners[f[:, 2]] - corners[f[:, 0]])
    middle = np.r_[np.repeat(k, across), 0, n - 1]
    if (g * stand[middle[f[:, 0]]]).sum() < 0:
        f, g = f[:, ::-1], -g
    normal = np.zeros_like(corners)
    for m in range(3):
        np.add.at(normal, f[:, m], g)
    if closed:
        b = np.vstack(under)
        down = np.cross(corners[b[:, 1]] - corners[b[:, 0]], corners[b[:, 2]] - corners[b[:, 0]])
        f = np.vstack([f, np.where(((down * stand[middle[b[:, 0]]]).sum(1) > 0)[:, None], b[:, ::-1], b)])
    normal = unit(normal)
    normal[:, 2] = np.maximum(normal[:, 2], level * np.hypot(normal[:, 0], normal[:, 1]) / np.sqrt(1 - level**2))
    normal = unit(normal)
    whole = np.r_[np.tile(np.where(cut[:, 1] < 0, 0.26, 1.0), n - 2), 0.75, 0.75] if crumbs else np.ones(len(corners))
    h.put(corners, f, "snow", 0.5, None, normal, whole, wound=True)


def roof(p: np.ndarray, wide: float, tall: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same from afar, four triangles: foot, two sides and ridge, tip, along three points. Gives corners, faces, normals."""
    side = unit(np.cross((p[2] - p[0]) * [1, 1, 0] + 1e-9, UP))
    k = 0.85 + 0.3 * ((seed % 97) / 97)
    v = np.array([p[0], p[1] + side * wide * k, p[1] + UP * tall, p[1] - side * wide * (2 - k), p[2]])
    v[1:4:2] -= UP * tall * 0.15
    return v, np.array([(0, 2, 1), (0, 3, 2), (4, 1, 2), (4, 2, 3)]), unit(np.array([UP, UP * 0.6 + side, UP, UP * 0.6 - side, UP + unit(p[2] - p[0]) * 0.5]))


def rings(inner: int) -> np.ndarray:
    """Where across a load its outline is asked, 0 to 1: close together where it rounds off."""
    return np.r_[0, 0.06, np.linspace(0.2, 0.86, inner), 0.955, 1] if inner > 1 else np.array([0, 0.1, 0.5, 0.9, 1])


def ends(t: np.ndarray, blunt: float = 0.5) -> np.ndarray:
    """How full a load is along itself, t 0 to 1: round at both ends."""
    a = np.clip(t / 0.26, 0, 1), np.clip((1 - t) / 0.27, 0, 1)
    return (1 - (1 - a[0]) ** 2) ** blunt * (1 - (1 - a[1]) ** 2) ** blunt


def parted(lo: float, hi: float, gaps: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """What is left of lo to hi without the gaps."""
    out = [(lo, hi)]
    for a, b in gaps:
        out = [p for x, y in out for p in ((x, min(y, a)), (max(x, b), y)) if p[1] - p[0] > 1e-6]
    return out


def skirt(p: np.ndarray, reach: np.ndarray, drop: np.ndarray, rng: np.random.Generator, tint: np.ndarray) -> tuple[np.ndarray, ...]:
    """Needles under one load: a roof over the line p, its eaves cut into teeth, all of it out of the densest part of the pictured sprays, so that it is a dark mass from a few steps off and needles from
    one. Gives corners, triangles, tints, places in the picture, normals. reach: how far to each side, drop: how far down, at each point."""
    n = len(p)
    _, side, _ = frame(p)
    odd, k = np.arange(n) % 2, np.arange(n - 1)
    v, f, c, m = [p], [], [np.tile(tint * 0.5, (n, 1))], [np.tile(UP, (n, 1))]
    uv = [np.stack([np.full(n, 0.60), np.where(odd, 0.33, 0.05)], -1)]
    at = n
    for s in (-1, 1):
        # One tooth to a stretch: from the ridge down to a tip that hangs out past the middle of it.
        t = rng.uniform(0.35, 0.9, n - 1)[:, None]
        far, low = rng.uniform(0.75, 1.3, n - 1), rng.uniform(0.7, 1.35, n - 1)
        r = (reach[:-1] + reach[1:]) / 2 * far
        v.append(p[:-1] * (1 - t) + p[1:] * t + side[:-1] * (s * r)[:, None] - UP * ((drop[:-1] + drop[1:]) / 2 * low)[:, None] + (p[1:] - p[:-1]) * 0.35)
        c.append(np.tile(tint * 1.5, (n - 1, 1)))
        m.append(unit(UP * 0.5 + side[:-1] * s))
        uv.append(np.stack([np.full(n - 1, 0.05), np.where(odd[:-1], 0.25, 0.12)], -1))
        # The teeth, and between two of them the web that joins them.
        f += [np.stack([k, k + 1, at + k], -1), np.stack([k[1:], at + k[1:], at + k[:-1]], -1)]
        at += n - 1
    return np.vstack(v), np.vstack(f), np.vstack(c), np.vstack(uv), np.vstack(m)
