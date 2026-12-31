"""How much room a head has: for every house, inside and out, how far it is at the height of a visitor's eyes to whatever is there, whether anybody thought of making it solid or not. For tools/pack.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

EYE, OVER, UNDER = 1.62, 0.09, 0.3
"""Metres over the feet, and how far up and down from there something is in a face's way: down to the chin, and so far under a slope that nobody gets past it."""
CELL, MOST, IN = 0.05, 0.5, 0.35
"""Metres a texel; what is further off than MOST does not matter, or deeper than IN inside of something."""
X, Y = (-13.0, 13.0), (-5.0, 12.0)
SHAPE = (round((Y[1] - Y[0]) / CELL), round((X[1] - X[0]) / CELL))
UPSTAIRS = 2.0
"""Metres up from which a floor belongs to the upper storey."""


def _within(poly: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    q, inside = np.asarray(poly, float), np.zeros(x.shape, bool)
    for a, b in zip(q, np.roll(q, 1, 0), strict=True):
        if a[1] != b[1]:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
    return inside


def _feet(floors: list[dict], ground: np.ndarray, up: bool) -> np.ndarray:
    """How high one stands at every texel, in the house's own metres; nan where nobody can on that storey."""
    y, x = np.meshgrid(Y[0] + CELL * (np.arange(SHAPE[0]) + 0.5), X[0] + CELL * (np.arange(SHAPE[1]) + 0.5), indexing="ij")
    feet = np.full(SHAPE, np.nan) if up else ground.copy()
    top = max((f["z"] for f in floors), default=0)
    for f in sorted(floors, key=lambda f: f["z"]):
        # Treads belong to both storeys; the upper floor itself only to its own.
        if (f["z"] > UPSTAIRS if up else f["z"] < top - 0.02 or top < UPSTAIRS):
            feet[_within(f["poly"], x, y)] = f["z"]
    return feet


def _marks(kit: Path, names: list[str], feet: np.ndarray, gone: list = []) -> np.ndarray:  # noqa: B006
    """The texels in which something is at the height of a face; not what lies in the boxes of `gone`, for that will not always be there."""
    hit = np.zeros(SHAPE, bool)
    know = feet[np.isfinite(feet)]
    if not len(know):
        return hit
    low, high = know.min() + EYE - UNDER, know.max() + EYE + OVER
    for name in names:
        d = np.load(kit / f"{name}.npz", allow_pickle=True)
        t = d["near_pos"][d["near_index"]].astype(np.float32)
        for lo, hi in gone:
            t = t[~((t >= np.minimum(lo, hi)) & (t <= np.maximum(lo, hi))).all((1, 2))]
        while len(t):
            lo, hi = t.min(1), t.max(1)
            t = t[(hi[:, 2] > low) & (lo[:, 2] < high) & (hi[:, 0] > X[0]) & (lo[:, 0] < X[1]) & (hi[:, 1] > Y[0]) & (lo[:, 1] < Y[1])]
            size = np.linalg.norm(t - np.roll(t, -1, 1), axis=2)
            small = size.max(1) < CELL * 0.8
            p = t[small].mean(1)
            j, i = ((p[:, 1] - Y[0]) / CELL).astype(int).clip(0, SHAPE[0] - 1), ((p[:, 0] - X[0]) / CELL).astype(int).clip(0, SHAPE[1] - 1)
            over = p[:, 2] - feet[j, i] - EYE
            on = (over > -UNDER) & (over < OVER)
            hit[j[on], i[on]] = True
            t, long = t[~small], size[~small].argmax(1)
            r = np.arange(len(t))
            a, b, c = t[r, long], t[r, (long + 1) % 3], t[r, (long + 2) % 3]
            h = (a + b) / 2
            t = np.concatenate([np.stack((a, h, c), 1), np.stack((h, b, c), 1)])
    return hit


def rooms(kit: Path, names: list[str], floors: list[dict], ground: np.ndarray, gone: list = []) -> list[tuple[bool, np.ndarray]]:  # noqa: B006
    """For each storey: whether it is the upper one, and metres to the nearest thing, 0 standing for -IN and 255 for MOST. `ground` is the snow's height at each texel, in the house's own metres."""
    out = []
    for up in (False, True):
        if up and not any(f["z"] > UPSTAIRS for f in floors):
            continue
        hit = _marks(kit, names, _feet(floors, ground, up), gone)
        # Inside of something it counts on downward, so that there is always a way out. A texel that is hit has something in its middle, more or less.
        far = np.where(hit, CELL - ndimage.distance_transform_edt(hit) * CELL, ndimage.distance_transform_edt(~hit) * CELL)
        out.append((up, np.round((np.clip(far, -IN, MOST) + IN) / (MOST + IN) * 255).astype(np.uint8)))
    return out
