"""Can one walk everywhere? Floods the plan from the doorstep with a body's radius (0.18 m indoors) and with wider ones, against the solids `party_in` was built with.
usage: uv run --with numpy --with scipy tools/party/pareach.py [DIR]     DIR: where party_in.json lies, out/kit left out. Says for each room how many square metres one can stand in, and how wide the way there is."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[2]
X0, Y0, X1, Y1, K = -10.4, -2.4, 9.6, 9.6, 0.03
THERE = {"hall": (-1.4, 0.2, 0.9, 7.6), "living": (1.1, 0.2, 6.5, 4.3), "behind": (5.4, 4.6, 6.3, 6.6), "picture": (1.1, 4.6, 3.0, 7.6), "kitchen": (-6.4, 0.2, -2.6, 3.8), "stove": (-6.4, 4.6, -1.6, 7.6), "wing": (6.7, 3.5, 9.2, 4.5), "coats": (6.7, 0.2, 9.2, 3.3),
         "bath": (6.5, 4.7, 9.2, 7.6), "garage": (-10.0, 0.2, -6.7, 7.6, 0.07), "drums": (-10.0, 0.2, -6.7, 3.0, 0.07), "garden": (-1.7, 7.9, 0.0, 9.0)}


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


def flood(stories: list[tuple[float, np.ndarray]], floors: list[tuple[float, np.ndarray]], start: tuple[int, int], r: float) -> dict[float, np.ndarray]:
    """Every place a body of radius r comes to, by the height it stands at. One storey, whose floors differ by less than a step: so it is one connected patch of the plan."""
    free = np.zeros(floors[0][1].shape, bool)
    high = np.full(free.shape, -9.0)
    for f, on in floors:
        high = np.where(on, np.maximum(high, f), high)
        free |= on
    for _, room in stories:
        free &= room >= r
    free[:, :LOW] = False
    patches, _ = label(free)
    mine = (patches == patches[start]) & free if free[start] else np.zeros_like(free)
    return {float(f): mine & (high == f) for f in np.unique(high[mine])} if mine.any() else {}


LOW = round((-0.8 - Y0) / K)


def main() -> None:
    info = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/kit").joinpath("party_in.json").read_text())
    outside = ROOT / "out/v5/party/shell/party.json"  # its steps and storm doors
    if outside.exists():
        more = json.loads(outside.read_text())
        info["solids"] += [q for q in more["solids"] if "poly" in q]
        info["floors"] += more["floors"]
    x, y = np.meshgrid(np.arange(X0, X1, K), np.arange(Y0, Y1, K), indexing="ij")
    solids = [s for s in info["solids"] if s["top"] >= 0.45]
    ground = min((s.get("z", 0.35) for s in solids), default=0.35)
    stories = [(z, np.min([away(s, x, y) for s in solids if s.get("z", ground) == z], axis=0)) for z in sorted({s.get("z", ground) for s in solids})]
    heights = sorted({f["z"] for f in info["floors"]})
    floors = [(z, np.any([away(f, x, y) == 0 for f in info["floors"] if f["z"] == z], axis=0)) for z in heights]
    start = (round(-X0 / K), round((-0.4 - Y0) / K))
    width = {r: flood(stories, floors, start, r) for r in (0.18, 0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.38, 0.40, 0.42)}
    ok = True
    for name, (a, b, c, d, *up) in THERE.items():
        level = up[0] if up else ground
        box = (x > a) & (x < c) & (y > b) & (y < d)
        here = lambda seen, box=box, level=level: sum(int((on & box).sum()) for z, on in seen.items() if abs(z - level) < 0.12)
        area = here(width[0.18]) * K * K
        wide = max((r for r, s in width.items() if here(s)), default=0)
        ok &= wide >= 0.27
        print(f"{name:12s} {area:5.2f} m2 to stand in, the way there {2 * wide:.2f} m wide" if wide else f"{name:12s} NOT REACHED")
    print(len(info["solids"]), "solids;", "every room can be reached" if ok else "SOMETHING IS SHUT")
    raise SystemExit(not ok)


main()
