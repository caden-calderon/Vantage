"""Draws the floor plan from layout.py and whatever `ladder_in` was last built with. usage: uv run --with pillow tools/home/draw.py    writes out/home/plan.png"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import HOLES, ROOMS, D, L, S, bands

ROOT = Path(__file__).resolve().parents[2]
K = 130
COLOUR = {"carpet": "#e4d8c4", "lino": "#d8dccb", "tile": "#cfd8dc", "wood": "#dcc4a0"}


def main() -> None:
    w, h = int((S - L + 1.2) * K), int((D + 2.4) * K)
    im = Image.new("RGB", (w, h), "#fbfaf6")
    d = ImageDraw.Draw(im)
    at = lambda x, y: ((x - L + 0.6) * K, h - (y + 1.6) * K)
    font = ImageFont.load_default(24)
    small = ImageFont.load_default(15)
    path = ROOT / "out/kit/ladder_in.json"
    info = json.loads(path.read_text()) if path.exists() else {"solids": [], "floors": [], "lamps": []}
    for f in info["floors"]:
        d.polygon([at(*q) for q in f["poly"]], fill=COLOUR.get(f["kind"], "#dddddd"))
    walls = {(round(min(p[0]), 2), round(min(p[1]), 2)) for p in ([list(zip(*s["poly"])) for s in info["solids"] if "poly" in s])}
    for s in info["solids"]:
        if "poly" in s:
            d.polygon([at(*q) for q in s["poly"]], fill="#b8a890", outline="#8a7a60")
        else:
            (x, y), r = at(*s["at"]), s["r"] * K
            d.ellipse((x - r, y - r, x + r, y + r), fill="#b8a890", outline="#8a7a60")
    for axis, lo, hi, a, b in bands():
        q = [(a, lo), (b, lo), (b, hi), (a, hi)] if axis == "x" else [(lo, a), (hi, a), (hi, b), (lo, b)]
        d.polygon([at(*p) for p in q], fill="#4a4238")
    for n, o in HOLES.items():
        q = [(o.a, o.lo), (o.b, o.hi)] if o.along == "x" else [(o.lo, o.a), (o.hi, o.b)]
        (x0, y1), (x1, y0) = at(*q[0]), at(*q[1])
        if o.kind in ("window", "shut"):
            d.rectangle((x0, y0, x1, y1), fill="#8ab4d8" if o.kind == "window" else "#a86a38")
    for l in info["lamps"]:
        if l["kind"] not in ("window",):
            (x, y), r = at(*l["at"][:2]), 6 + 14 * l["much"] ** 0.5
            d.ellipse((x - r, y - r, x + r, y + r), outline="#e08000", width=3)
    for n, r in ROOMS.items():
        cx, cy = (sum(q[i] for q in r.poly[:3:2]) / 2 for i in (0, 1))
        small_ = "clos" in n or n == "coats"
        d.text(at(cx, cy), n.replace("_", "\n"), fill="#202020", font=small if small_ else font, anchor="mm")
    x, y = at(L, -1.2)
    d.line((x, y, x + K, y), fill="#202020", width=4)
    d.text((x + K + 10, y), "1 m; street below", fill="#202020", font=small, anchor="lm")
    (ROOT / "out/home").mkdir(exist_ok=True)
    im.save(ROOT / "out/home/plan.png")
    print("wrote out/home/plan.png", len(walls), "solids")


main()
