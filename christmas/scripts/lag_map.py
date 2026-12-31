"""The walk seen from above, with every late frame where it happened. usage: lag_map.py FILE.jsonl OUT.png (called by lag.mjs report)."""
import itertools
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

source, out = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads((Path(__file__).parent.parent / "plan/plan.json").read_text())
pages = [o["page"] for o in map(json.loads, source.read_text().splitlines()) if "frames" in o.get("page", {})]
S, W, H = 7, 1500, 1150


def at(x: float, z: float) -> tuple[float, float]:
    """A spot of the world on the picture; the street lies round the middle."""
    return W / 2 + x * S, H / 2 + z * S


im = Image.new("RGB", (W, H), "#11141c")
d = ImageDraw.Draw(im)
d.line([at(*p) for p in [*plan["road"]["line"], plan["road"]["line"][0]]], fill="#262c3a", width=round(plan["road"]["half"] * 2 * S))
for lot in plan["lots"]:
    c, s = math.cos(lot["yaw"]), math.sin(lot["yaw"])
    corners = [at(lot["x"] + x * c + z * s, lot["z"] - x * s + z * c) for x, z in ((-7, 0), (7, 0), (7, -8), (-7, -8))]
    d.polygon(corners, fill="#232a38", outline="#56607a")
    d.text((sum(p[0] for p in corners) / 4 - 24, sum(p[1] for p in corners) / 4 - 6), lot["name"], fill="#9fb0d0")
for page in pages:
    trail = [t for t in page.get("trail", [])]
    for a, b in itertools.pairwise(trail):
        if math.hypot(a[1] - b[1], a[3] - b[3]) < 4:
            d.line([at(a[1], a[3]), at(b[1], b[3])], fill="#4d7a5a" if b[5] else "#3f5f8f", width=2)
for late in sorted((q for p in pages for q in p["late"]), key=lambda q: q["gap"]):
    x, z = at(late["pos"][0], late["pos"][2])
    r = 2 + min(14, late["gap"] / 14)
    d.ellipse((x - r, z - r, x + r, z + r), outline="#ff5548" if late["gap"] > 60 else "#ffb84a", width=2)
    if late["gap"] > 90:
        d.text((x + r + 2, z - 6), f"{late['gap']:.0f}", fill="#ffd0c8")
for mark in (m for p in pages for m in p["marks"]):
    x, z = at(mark["pos"][0], mark["pos"][2])
    d.line((x - 7, z - 7, x + 7, z + 7), fill="#ffffff", width=2)
    d.line((x - 7, z + 7, x + 7, z - 7), fill="#ffffff", width=2)
d.text((14, 14), "late frames: yellow over 25 ms, red over 60; white cross: K; green indoors, blue outside", fill="#c8cede")
im.save(out)
