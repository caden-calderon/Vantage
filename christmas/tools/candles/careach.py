"""Can one walk everywhere? Floods the plan from the doorstep, up the stairs as well, with a body's radius (0.18 m indoors) and with wider ones, against the solids `candles_in` was built with.
usage: uv run --with numpy tools/candles/careach.py [DIR]     DIR: where candles_in.json lies, out/kit left out. Says for each room how many square metres one can stand in, and how wide the way there is."""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
X0, Y0, X1, Y1, K = -6.6, -2.4, 6.8, 9.4, 0.03
THERE = {"library": (-6.2, 0.2, -1.8, 7.8), "hall": (-0.6, 0.2, 1.1, 3.9), "dining": (1.3, 0.2, 6.4, 3.9), "kitchen": (0.2, 4.2, 6.4, 7.8), "secret": (-1.6, 5.3, 0.0, 7.8), "garden door": (1.15, 7.84, 2.05, 7.99), "second step": (-1.6, 2.1, -0.8, 2.34, 1.13), "head": (-1.6, 5.2, -0.8, 6.0, 3.45),
         "landing": (-0.5, 0.3, 1.1, 5.0, 3.45), "spare": (1.3, 0.2, 4.0, 3.9, 3.45), "bedroom": (-6.2, 0.2, -1.8, 3.9, 3.45)}
"""x0, y0, x1, y1, and how high it lies if not on the ground."""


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


STEP, OVER, UNDER = 0.55, 1.9, 1.2
"""As the page has them (src/world/floors.ts, obstacles.ts): how high a step is taken; how far over and under its own floor a solid counts."""


def flood(stories: list[tuple[float, np.ndarray]], floors: list[tuple[float, np.ndarray]], start: tuple[int, int], r: float) -> dict[tuple[int, int], set[float]]:
    """Every place a body of radius r comes to, and how high it stands there: storeys may lie over each other."""
    seen: dict[tuple[int, int], set[float]] = {start: {0.0}}
    line = deque([(*start, 0.0)])
    nx, ny = floors[0][1].shape
    while line:
        i, j, h = line.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if not (0 <= a < nx and LOW <= b < ny):
                continue
            z = max((f for f, on in floors if on[a, b] and f <= h + STEP), default=None)
            if z is None:
                z = min((f for f, on in floors if on[a, b]), default=0.0)
            if z in seen.get((a, b), ()) or any(room[a, b] < r and s - UNDER <= z <= s + OVER for s, room in stories):
                continue
            seen.setdefault((a, b), set()).add(z)
            line.append((a, b, z))
    return seen


LOW = round((-0.8 - Y0) / K)


def main() -> None:
    info = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/kit").joinpath("candles_in.json").read_text())
    x, y = np.meshgrid(np.arange(X0, X1, K), np.arange(Y0, Y1, K), indexing="ij")
    solids = [s for s in info["solids"] if s["top"] >= 0.45]
    for q in info.get("pieces", []):  # as it is once everything has swung that swings
        if q["does"] == "swings":
            t, hinge = np.radians(q["turn"]), np.array(q["hinge"])
            for s in solids:
                if "poly" in s and ((c := np.array(s["poly"])) >= np.array(q["lo"][:2]) - 0.02).all() and (c <= np.array(q["hi"][:2]) + 0.02).all():
                    s["poly"] = ((c - hinge) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + hinge).tolist()
    ground = min((s.get("z", 0.75) for s in solids), default=0.75)
    stories = [(z, np.min([away(s, x, y) for s in solids if s.get("z", ground) == z], axis=0)) for z in sorted({s.get("z", ground) for s in solids})]
    heights = sorted({f["z"] for f in info["floors"]})
    floors = [(z, np.any([away(f, x, y) == 0 for f in info["floors"] if f["z"] == z], axis=0)) for z in heights]
    start = (round(-X0 / K), round((-0.4 - Y0) / K))
    width = {r: flood(stories, floors, start, r) for r in (0.18, 0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.38)}
    ok = True
    for name, (a, b, c, d, *up) in THERE.items():
        level = up[0] if up else ground
        here = lambda seen, a=a, b=b, c=c, d=d, level=level: sum(1 for (i, j), zs in seen.items() if a < X0 + i * K < c and b < Y0 + j * K < d and any(abs(z - level) < 0.12 for z in zs))
        area = here(width[0.18]) * K * K
        wide = max((r for r, s in width.items() if here(s)), default=0)
        ok &= wide > 0
        print(f"{name:12s} {area:5.2f} m2 to stand in, the way there {2 * wide:.2f} m wide" if wide else f"{name:12s} NOT REACHED")
    print(len(info["solids"]), "solids;", "every room can be reached" if ok else "SOMETHING IS SHUT")
    raise SystemExit(not ok)


main()
