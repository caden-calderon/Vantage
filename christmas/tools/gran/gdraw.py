"""Draws the grandmother's floor plan from gplan.py and whatever `grandmother_in` was last built with: walls dark, what else stops a body brown, leaves and their swing, lamps orange. usage: uv run --with pillow tools/gran/gdraw.py [DIR]
DIR: where grandmother_in.json lies, out/kit left out. Writes out/v3/gran/plan.png"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gplan import (
    FOOT,
    HOLES,
    NAME,
    RIGHT,
    ROOMS,
    SIDE,
    STEP,
    TREAD,
    D,
    L,
    R,
    rects,
    solid,
)

ROOT = Path(__file__).resolve().parents[2]
K = 130
COLOUR = {"carpet": "#e4d8c4", "lino": "#d8dccb", "tile": "#cfd8dc", "wood": "#e2cba8"}


def main() -> None:
    w, h = int((R - L + 1.2) * K), int((D + 2.4) * K)
    im = Image.new("RGB", (w, h), "#fbfaf6")
    d = ImageDraw.Draw(im)
    at = lambda x, y: ((x - L + 0.6) * K, h - (y + 1.6) * K)
    font, small = ImageFont.load_default(24), ImageFont.load_default(15)
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/kit") / f"{NAME}.json"
    info = json.loads(path.read_text()) if path.exists() else {"solids": [], "floors": [], "lamps": []}
    for f in info["floors"]:
        d.polygon([at(*q) for q in f["poly"]], fill=COLOUR.get(f["kind"], "#dddddd"))
    for s in info["solids"]:
        if "poly" in s:
            d.polygon([at(*q) for q in s["poly"]], fill="#c4b498", outline="#8a7a60")
        else:
            (x, y), r = at(*s["at"]), s["r"] * K
            d.ellipse((x - r, y - r, x + r, y + r), fill="#c4b498", outline="#8a7a60")
    for x0, y0, x1, y1 in solid():
        (a, b), (c, e) = at(x0, y1), at(x1, y0)
        d.rectangle((a, b, c, e), fill="#4a4238")
    for k in range(STEP):
        d.line((*at(SIDE, FOOT + k * TREAD), *at(RIGHT, FOOT + k * TREAD)), fill="#8a7a60", width=2)
    for o in HOLES.values():
        q = [(o.a, o.lo), (o.b, o.hi)] if o.along == "x" else [(o.lo, o.a), (o.hi, o.b)]
        (x0, y1), (x1, y0) = at(*q[0]), at(*q[1])
        if o.kind in ("window", "shut", "niche", "hearth"):
            d.rectangle((x0, y0, x1, y1), fill={"window": "#8ab4d8", "shut": "#a86a38", "niche": "#e8dcc0", "hearth": "#7a3a2a"}[o.kind])
        if o.swing:  # the quarter circle its edge describes, from shut to as far as it stands open
            wide, face = o.b - o.a, o.hi if o.into > 0 else o.lo
            u, s = (o.a, 1) if o.hinge < 0 else (o.b, -1)
            way = [(u + s * wide * math.cos(math.radians(t)), face + o.into * wide * math.sin(math.radians(t))) for t in [o.swing * i / 12 for i in range(13)]]
            d.line([at(*(v if o.along == "x" else v[::-1])) for v in way], fill="#c04020", width=2)
            d.line([at(*(v if o.along == "x" else v[::-1])) for v in ((u, face), way[-1])], fill="#c04020", width=4)
    for lamp in info["lamps"]:
        if lamp["kind"] != "window":
            (x, y), r = at(*lamp["at"][:2]), 6 + 14 * lamp["much"] ** 0.5
            d.ellipse((x - r, y - r, x + r, y + r), outline="#e08000", width=3)
    for n, r in ROOMS.items():
        x0, y0, x1, y1 = max(rects(r.poly), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        spot = {"hall": (-0.4, 2.6)}.get(n, ((x0 + x1) / 2, (y0 + y1) / 2))
        d.text(at(*spot), n, fill="#202020", font=small if n == "linen" else font, anchor="mm")
        area = sum((c - a) * (e - b) for a, b, c, e in rects(r.poly))
        if n != "linen":
            d.text((at(*spot)[0], at(*spot)[1] + 22), f"{area:.1f} m2", fill="#605040", font=small, anchor="mm")
    x, y = at(L, -1.2)
    d.line((x, y, x + K, y), fill="#202020", width=4)
    d.text((x + K + 10, y), "1 m; street below", fill="#202020", font=small, anchor="lm")
    out = ROOT / "out/v3/gran/plan.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print("wrote", out.relative_to(ROOT), f"{len(info['solids'])} solids")


main()
