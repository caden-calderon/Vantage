"""How much of the sky a tree covers, seen level from eight sides, in squares of 0.4 m. numpy only: `bare.py` matches its levels by it, `levels.py` checks what came out."""

from __future__ import annotations

import numpy as np

CELL = 0.4


def pictures(p: np.ndarray, f: np.ndarray, white: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sides, high, wide) of what wood and needles cover, and of what snow does. p corners, f triangles, white: which of these are snow. A closed limb counts twice, as it does in every level."""
    t = p[f]
    # A triangle is spread over the squares it lies in by points strewn evenly on it.
    n = np.clip(np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / 0.15).astype(int), 1, 40)
    who = np.repeat(np.arange(len(t)), n)
    u, v = np.random.default_rng(1).uniform(size=(2, len(who)))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    q = t[who, 0] + u[:, None] * (t[who, 1] - t[who, 0]) + v[:, None] * (t[who, 2] - t[who, 0])
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
    out = []
    for kind in (~white, white):
        views = []
        for a in np.arange(8) * np.pi / 8:
            x = q @ np.array([-np.sin(a), np.cos(a), 0])
            w = (np.abs(normal @ np.array([np.cos(a), np.sin(a), 0])) / n)[who] * kind[who]
            i, j = np.floor(q[:, 2] / CELL).astype(int) + 2, np.floor(x / CELL).astype(int) + 30
            m = np.zeros((60, 60))
            ok = (i >= 0) & (i < 60) & (j >= 0) & (j < 60)
            np.add.at(m, (i[ok], j[ok]), w[ok] / CELL**2)
            views.append(1 - np.exp(-m))
        out.append(np.array(views))
    return out[0], out[1]
