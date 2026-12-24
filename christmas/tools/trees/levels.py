# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Do the levels of a tree stand in for one another? usage: uv run tools/trees/levels.py [--trial] NAME ...     (after tools/kit/export.py, or a trial's own export)

Seen level from eight sides, in squares of 0.4 m: how much of the sky wood and needles cover, and snow, in each level against the one before; how alike the two pictures are (1 is the same), and how far
the outline moves. A change that shows is one where cover differs by more than a tenth or the likeness falls under 0.9.
"""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cover import CELL, pictures

KIT = Path(__file__).resolve().parents[2] / "out/kit"


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = KIT / "trial" if "--trial" in sys.argv else KIT
    for name in names:
        z = np.load(root / f"{name}.npz")
        parts = [k for k in ("near", "far", "speck") if f"{k}_pos" in z]
        got = {k: pictures(z[f"{k}_pos"].astype(float), z[f"{k}_index"], z[f"{k}_mat"][z[f"{k}_index"][:, 0]] == 0) for k in parts}
        for a, b in pairwise(parts):
            (d0, s0), (d1, s1) = got[a], got[b]
            crown = slice(6 if d0[:, 12:].any() else 2, 60)
            like = np.corrcoef(d0[:, crown].ravel(), d1[:, crown].ravel())[0, 1]
            edge = lambda m: [np.flatnonzero((v > 0.02).any(k)).astype(float)[[0, -1]] * CELL for v in m for k in (0, 1)]
            move = np.mean([np.abs(x - y).mean() for x, y in zip(edge(d0), edge(d1))])
            print(f"{name:11} {a:>4} to {b:5}: dark {d1[:, crown].sum() / d0[:, crown].sum():.2f}, snow {s1[:, crown].sum() / max(s0[:, crown].sum(), 1e-6):.2f}, alike {like:.2f}, outline moves {move:.2f} m")


main()
