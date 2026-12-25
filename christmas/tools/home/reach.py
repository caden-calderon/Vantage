"""Can one walk everywhere? Floods the plan from the doorstep with a body's radius and with wider ones, against the solids `ladder_in` was built with.
usage: uv run --with numpy tools/home/reach.py [DIR]     DIR: where ladder_in.json lies, out/kit left out. Says for each room how many square metres one can stand in, and how wide the way there is."""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
X0, Y0, X1, Y1, K = -9.3, -2.0, 4.2, 7.8, 0.03
ROOMS = {"living": (-4.4, 0.2, 0.95, 4.3), "hall": (-8.8, 3.35, -4.5, 4.3), "dining": (1.05, 0.2, 3.7, 4.3), "kitchen": (-1.8, 4.4, 3.7, 7.4), "girl": (-8.8, 0.2, -6.1, 3.2), "bath": (-6, 0.2, -4.5, 3.2), "baby": (-8.8, 4.4, -6.25, 7.4),
         "parents": (-6.15, 4.4, -2.6, 7.4)}


def away(s: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from a solid, 0 within it."""
    if "poly" not in s:
        return np.maximum(np.hypot(x - s["at"][0], y - s["at"][1]) - s["r"], 0)
    p = np.array(s["poly"])
    d, inside = np.full(x.shape, 9.0), np.zeros(x.shape, bool)
    for a, b in zip(p, np.roll(p, -1, 0), strict=True):
        e = b - a
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / max(e @ e, 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * e[0], y - a[1] - t * e[1]))
        if a[1] != b[1]:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
    return np.where(inside, 0, d)


def flood(free: np.ndarray, start: tuple[int, int], limit: np.ndarray) -> np.ndarray:
    seen, line = np.zeros_like(free), deque([start])
    seen[start] = True
    while line:
        i, j = line.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and limit[a, b] and not seen[a, b]:
                seen[a, b] = True
                line.append((a, b))
    return seen


def main() -> None:
    info = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/kit").joinpath("ladder_in.json").read_text())
    x, y = np.meshgrid(np.arange(X0, X1, K), np.arange(Y0, Y1, K), indexing="ij")
    room = np.min([away(s, x, y) for s in info["solids"]], axis=0)
    start, limit = (round(-X0 / K), round((-0.4 - Y0) / K)), y > -0.8
    width = {r: flood(room >= r, start, limit) for r in (0.17, 0.30, 0.33, 0.36, 0.38)}
    ok = True
    for name, (a, b, c, d) in ROOMS.items():
        here = (x > a) & (x < c) & (y > b) & (y < d)
        area = (here & width[0.17]).sum() * K * K
        wide = max((r for r, s in width.items() if (here & s).any()), default=0)
        ok &= wide > 0
        print(f"{name:8s} {area:5.2f} m2 to stand in, the way there {2 * wide:.2f} m wide" if wide else f"{name:8s} NOT REACHED")
    print(len(info["solids"]), "solids;", "every room can be reached" if ok else "SOMETHING IS SHUT")
    raise SystemExit(not ok)


main()
