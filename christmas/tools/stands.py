# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow", "numba"]
# ///
"""Does everything stand where it was put? usage: uv run tools/stands.py [METRES]     METRES: from which depth on two things in one another are told, 0.05

Three lists: what hangs over the snow (nothing of it comes down to the ground under it), what stands on a slope so that one side hangs free, and which two things of the plan stand in each other (things, houses, walk-in insides,
trunks). tools/kit/clash.py does the same within one asset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "light"))
from world import D, W, everything, heights

LEAST = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
UPHELD = ("_step", "_porch", "_line", "ladder_leaning", "cat_notice")
"""Built in a house's axes, or leaning on something."""


def cloud(v: np.ndarray, corner: np.ndarray, apart: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Points all over a shape, about so far apart, and which way each looks."""
    t = v[corner.reshape(-1, 3)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(2 * area, 1e-12)[:, None]
    many = np.clip(np.ceil(area / apart**2), 1, 400).astype(int)
    which = np.repeat(np.arange(len(t)), many)
    rng = np.random.default_rng(0)
    a, b = rng.random(len(which)), rng.random(len(which))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    return t[which, 0] + (t[which, 1] - t[which, 0]) * a[:, None] + (t[which, 2] - t[which, 0]) * b[:, None], n[which]


def main() -> None:
    h = heights()
    per = h.shape[1] / W
    ground = lambda p: ndimage.map_coordinates(h, [(p[:, 2] + D / 2) * per - 0.5, (p[:, 0] + W / 2) * per - 0.5], order=1, mode="grid-wrap")
    placed = [p for p in everything(say=False) if p.asset.split("_")[0] not in ("weeds", "brush", "bramble")]
    seen, clouds = {}, {}
    hang, lean = [], []
    for k, p in enumerate(placed):
        if p.tree and not (abs(p.at[0]) < 100 and abs(p.at[2]) < 90):
            continue
        part = p.parts["near"]
        if p.tree:  # the trunk alone: boughs may touch what they like
            continue
        if p.asset not in seen:
            seen[p.asset] = cloud(np.asarray(part["pos"], float), np.asarray(part["index"], int))
        v, n = seen[p.asset]
        q = p.put(v)
        clouds[k] = (q, p.way(n))
        if p.thing < 0 or p.asset.endswith(UPHELD) or p.asset in UPHELD:
            continue
        up = q[:, 1] - ground(q)
        low = q[up < np.quantile(up, 0.03) + 0.02]
        name = f"{p.asset} at {p.at[0]:.1f},{p.at[2]:.1f}"
        if up.min() > 0.012:
            hang.append((up.min(), f"{name}: {up.min() * 100:.1f} cm over the snow"))
        else:
            # Its foot in eight directions: how far each hangs free.
            foot = q[q[:, 1] < q[:, 1].min() + 0.12]
            a = np.floor((np.arctan2(foot[:, 2] - low[:, 2].mean(), foot[:, 0] - low[:, 0].mean()) / np.pi + 1) * 4).astype(int) % 8
            free = [up[q[:, 1] < q[:, 1].min() + 0.12][a == s].min() for s in range(8) if (a == s).any()]
            if max(free) > 0.05:
                lean.append((max(free), f"{name}: one side {max(free) * 100:.0f} cm free"))
    pairs = []
    keys = list(clouds)
    box = {k: (clouds[k][0].min(0), clouds[k][0].max(0)) for k in keys}
    trees = {}
    for x, i in enumerate(keys):
        for j in keys[x + 1 :]:
            (a0, a1), (b0, b1) = box[i], box[j]
            if (a0 > b1).any() or (b0 > a1).any() or {placed[i].asset, placed[j].asset} in ({"great_spruce", "train"},) or placed[i].asset + "_in" == placed[j].asset or placed[j].asset + "_in" == placed[i].asset:
                continue
            deep = []
            for s, t in ((i, j), (j, i)):
                q = clouds[s][0]
                q = q[((q > box[t][0]) & (q < box[t][1])).all(1)]
                if not len(q):
                    deep.append((0.0, None))
                    continue
                tree = trees.setdefault(t, cKDTree(clouds[t][0]))
                d, at = tree.query(q, distance_upper_bound=0.6)
                ok = np.isfinite(d)
                q, d, at = q[ok], d[ok], at[ok]
                into = -np.einsum("ij,ij->i", q - clouds[t][0][at], clouds[t][1][at])
                # Behind the nearest face and straight behind it, or it is only beside its edge.
                real = into > 0.8 * d
                deep.append((float(into[real].max()), q[real][into[real].argmax()]) if real.any() else (0.0, None))
            most = max(deep, key=lambda v: v[0])
            if most[0] > LEAST:
                c = most[1]
                pairs.append((most[0], f"{placed[i].asset} x {placed[j].asset}: {most[0] * 100:.0f} cm at {c[0]:.2f},{c[1]:.2f},{c[2]:.2f}"))
    for title, rows in (("hangs over the snow", hang), ("one side free", lean), ("in each other", pairs)):
        print(f"# {title}: {len(rows)}")
        print("\n".join(t for _, t in sorted(rows, key=lambda r: -r[0])[:45]))


main()
