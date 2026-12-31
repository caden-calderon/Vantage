# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Where something round is made of too few flats: by how many millimetres its outline cuts the corner, worst places first. What gives a thing away on the tape is its shape, long before its surface.

usage: uv run tools/corners.py ASSET ... [--mm 1.5] [--top 25] [--at x,y,z]     KIT=folder for shapes built elsewhere; --at lists only what is within 0.4 m of there
An edge counts if the two flats beside it meet at 13 to 65 degrees: less is round enough, more is a real edge. Flat to round it is off by width / 2 * tan(angle / 4). On the tape a line is 1.5 mm at 1 m.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("KIT") or ROOT / "out/kit")
sys.path.insert(0, str(ROOT / "tools/kit"))
from palette import PALETTE

NAMES = list(PALETTE)
LEAFY = {"needles", "sprig", "sprigs", "snow", "leaf", "bark", "lace", "ice"}
"""Rough by nature, or cut out of a picture."""


def corners(name: str, mm: float) -> tuple[list[tuple], int]:
    d = np.load(KIT / f"{name}.npz", allow_pickle=True)
    pos, tri = d["near_pos"].astype(float), d["near_index"]
    kind = np.array([NAMES[m] for m in d["near_mat"][tri[:, 0]]])
    # Points at one place are one point, however their light and picture are cut.
    _, weld = np.unique(np.round(pos * 5000).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    t, p = weld[tri], pos[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = (area > 1e-10) & ~np.isin(kind, list(LEAFY))
    n /= np.maximum(area, 1e-12)[:, None]
    faces = np.flatnonzero(ok)
    a, b = np.concatenate([t[faces, k] for k in range(3)]), np.concatenate([t[faces, (k + 1) % 3] for k in range(3)])
    of = np.tile(faces, 3)
    long = np.concatenate([np.linalg.norm(p[faces, k] - p[faces, (k + 1) % 3], axis=1) for k in range(3)])
    mid = np.concatenate([(p[faces, k] + p[faces, (k + 1) % 3]) / 2 for k in range(3)])
    key = np.minimum(a, b).astype(np.int64) * (weld.max() + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    i, j = order[same], order[same + 1]
    # Beside each other and wound alike, so that they are one skin.
    alike = a[i] == b[j]
    i, j = i[alike], j[alike]
    angle = np.arccos(np.clip((n[of[i]] * n[of[j]]).sum(1), -1, 1))
    # The narrower of the two: beside a table's broad top a bevel is a small thing.
    wide = np.minimum(area[of[i]], area[of[j]]) / np.maximum(long[i], 1e-9)
    off = wide / 2 * np.tan(angle / 4) * 1000
    # A mitred frame's flat pieces meet along a short cut and run on far beyond it: a true edge.
    bad = (wide < 4 * long[i]) & (angle > np.radians(13)) & (angle < np.radians(65)) & (off > mm) & (long[i] > 0.004)
    i, j, off, angle = i[bad], j[bad], off[bad], angle[bad]
    if not len(i):
        return [], 0
    # What hangs together is one thing.
    m = len(tri)
    links = np.concatenate([np.stack([t[:, 0], t[:, 1]]), np.stack([t[:, 1], t[:, 2]])], 1)
    size = weld.max() + 1
    _, part = connected_components(coo_matrix((np.ones(links.shape[1]), links), (size, size)), directed=False)
    whose = part[t[of[i], 0]]
    count = np.bincount(part[t[:, 0]], minlength=part.max() + 1)
    found = []
    for w in np.unique(whose):
        on = whose == w
        if on.sum() < 3:
            continue
        at, mine = mid[i][on], part[t[:, 0]] == w
        box = np.ptp(p[mine].reshape(-1, 3), axis=0)
        # How much there is to see: millimetres off, along how many metres.
        found.append((float((off[on] * long[i][on]).sum()), float(np.percentile(off[on], 80)), float(np.degrees(np.median(angle[on]))), int(count[w]), kind[of[i][on][0]], at.mean(0), box))
    return sorted(found, key=lambda f: -f[0]), m


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("assets", nargs="+")
    ask.add_argument("--mm", type=float, default=1.5)
    ask.add_argument("--top", type=int, default=25)
    ask.add_argument("--at", type=lambda s: np.array([float(v) for v in s.split(",")]))
    o = ask.parse_args()
    for name in o.assets:
        found, m = corners(name, o.mm)
        if o.at is not None:
            found = [f for f in found if np.linalg.norm(f[5] - o.at) < 0.4]
        print(f"{name}: {len(found)} things with corners where they should be round, among {m:,} triangles")
        for much, off, deg, n, what, at, box in found[: o.top]:
            print(f"  {off:5.1f} mm off, {deg:3.0f} deg a flat, {much:7.1f} in all | {what:<16} {n:6} tri | {' x '.join(f'{v * 100:.0f}' for v in box):>14} cm | at {at[0]:6.2f},{at[1]:6.2f},{at[2]:5.2f}")


if __name__ == "__main__":
    main()
