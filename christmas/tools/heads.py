# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""What a visitor's eyes come so near to that the lens sees through it: out/heads.json (scripts/heads.mjs) against the built shapes. usage: uv run tools/heads.py [HOUSE ...]   KIT=folder for shapes built elsewhere"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("KIT", ROOT / "out/kit"))
sys.path.insert(0, str(ROOT / "tools/kit"))
from palette import PALETTE

NAMES = list(PALETTE)
NEAR, FINE = 0.078, 0.03
"""Metres from the eye to the corner of what the lens cuts off (0.05 m ahead of it), and how closely surfaces are read."""


def points(name: str, eyes: cKDTree) -> tuple[np.ndarray, np.ndarray]:
    """Points all over whatever comes near an eye, and what each is of. What is too far away to matter is dropped before it is cut finer."""
    d = np.load(KIT / f"{name}.npz", allow_pickle=True)
    t, m = d["near_pos"][d["near_index"]].astype(float), d["near_mat"][d["near_index"][:, 0]]
    done, kinds = [np.zeros((0, 3))], [np.zeros(0, int)]
    while len(t):
        mid = t.mean(1)
        reach = np.linalg.norm(t - mid[:, None], axis=2).max(1)
        on = eyes.query(mid, workers=1)[0] < reach + NEAR
        t, m, mid, reach = t[on], m[on], mid[on], reach[on]
        small = reach < FINE / 2
        done.append(mid[small])
        kinds.append(m[small])
        t, m = t[~small], m[~small]
        # Halved across the longest side, so that slivers do not turn into dust.
        long = np.linalg.norm(t - np.roll(t, -1, 1), axis=2).argmax(1)
        r = np.arange(len(t))
        a, b, c = t[r, long], t[r, (long + 1) % 3], t[r, (long + 2) % 3]
        h = (a + b) / 2
        t, m = np.concatenate([np.stack((a, h, c), 1), np.stack((h, b, c), 1)]), np.tile(m, 2)
    return np.concatenate(done), np.concatenate(kinds)


def look(job: tuple[str, list]) -> str:
    house, places = job
    e = np.array(places)
    tree = cKDTree(e[:, :3])
    cloud = [points(n, tree) for n in (house, f"{house}_in") if (KIT / f"{n}.npz").exists()]
    p, m = np.concatenate([c[0] for c in cloud]), np.concatenate([c[1] for c in cloud])
    d, i = cKDTree(p).query(e[:, :3], distance_upper_bound=NEAR)
    found: dict[tuple, list] = {}
    for q, dist, j in zip(e, d, i, strict=True):
        if np.isfinite(dist):
            found.setdefault((round(q[0] / 0.5), round(q[1] / 0.5), round(q[2], 1), NAMES[m[j]], bool(q[3])), []).append((dist, *q[:2]))
    lines = [f"{house}: {sum(map(len, found.values()))} of {len(e)} places"]
    for (_, _, z, what, inside), v in sorted(found.items(), key=lambda kv: -len(kv[1]))[:12]:
        at = min(v)
        lines.append(f"   {'in ' if inside else 'out'} x {at[1]:6.2f} y {at[2]:6.2f} eyes {z:.1f}: {what}, {at[0] * 100:.0f} cm, {len(v)} places")
    return "\n".join(lines)


def main() -> None:
    eyes = json.loads((ROOT / "out/heads.json").read_text())
    with Pool(int(os.environ.get("JOBS", 6))) as pool:
        for text in pool.imap(look, [(h, eyes[h]) for h in sys.argv[1:] or eyes]):
            print(text, flush=True)


if __name__ == "__main__":
    main()
