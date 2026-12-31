"""Draws both storeys of the retired teachers' house from caplan.py and whatever `candles_in` was last built with: walls dark, what else stops a body brown, leaves and their swing red, lamps orange, what answers to a visitor blue.
usage: uv run --with pillow --with numpy tools/candles/cadraw.py [DIR]     DIR: where candles_in.json lies, out/kit left out. Writes out/v5/candles/plan.png"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parents[k] / q) for k, q in ((0, ""), (1, "blue"))]
from caplan import FLOOR, HOLES, HOLES_UP, NAME, ROOMS, UP, UPPER, D, L, R, rects, solid

ROOT = Path(__file__).resolve().parents[2]
K = 92
COLOUR = {"carpet": "#e4d8c4", "lino": "#d8dccb", "tile": "#cfd8dc", "wood": "#e2cba8"}


def main() -> None:
    w, h = int((R - L + 1.0) * K), int((D + 2.2) * K)
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/kit") / f"{NAME}.json"
    info = json.loads(path.read_text()) if path.exists() else {"solids": [], "floors": [], "lamps": []}
    both = Image.new("RGB", (w * 2, h), "#fbfaf6")
    for n, (rooms, holes, z) in enumerate(((ROOMS, HOLES, FLOOR), (UPPER, HOLES_UP, FLOOR + UP))):
        im = Image.new("RGB", (w, h), "#fbfaf6")
        d = ImageDraw.Draw(im)
        at = lambda x, y: ((x - L + 0.5) * K, h - (y + 1.4) * K)
        font, small = ImageFont.load_default(22), ImageFont.load_default(14)
        here = lambda v: v < FLOOR + UP - 0.3 if n == 0 else v > FLOOR + UP - 0.3  # noqa: B023
        for f in info["floors"]:
            if here(f["z"]):
                d.polygon([at(*q) for q in f["poly"]], fill=COLOUR.get(f["kind"], "#dddddd"), outline="#c8b48c" if n == 0 else None)
        for s in info["solids"]:
            if not here(s.get("z", FLOOR)):
                continue
            if "poly" in s:
                d.polygon([at(*q) for q in s["poly"]], fill="#c4b498", outline="#8a7a60")
            else:
                (x, y), r = at(*s["at"]), s["r"] * K
                d.ellipse((x - r, y - r, x + r, y + r), fill="#c4b498", outline="#8a7a60")
        for x0, y0, x1, y1 in solid(n == 1):
            (a, b), (c, e) = at(x0, y1), at(x1, y0)
            d.rectangle((a, b, c, e), fill="#4a4238")
        for o in holes.values():
            q = [(o.a, o.lo), (o.b, o.hi)] if o.along == "x" else [(o.lo, o.a), (o.hi, o.b)]
            (x0, y1), (x1, y0) = at(*q[0]), at(*q[1])
            if o.kind in ("window", "shut", "light", "round"):
                d.rectangle((x0, y0, x1, y1), fill="#a86a38" if o.kind == "shut" else "#8ab4d8")
            if o.swing:  # the quarter circle its edge describes, from shut to as far as it stands open
                wide, face = o.b - o.a, o.hi if o.into > 0 else o.lo
                u, s = (o.a, 1) if o.hinge < 0 else (o.b, -1)
                way = [(u + s * wide * math.cos(math.radians(t)), face + o.into * wide * math.sin(math.radians(t))) for t in [o.swing * i / 12 for i in range(13)]]
                d.line([at(*(v if o.along == "x" else v[::-1])) for v in way], fill="#c04020", width=2)
                d.line([at(*(v if o.along == "x" else v[::-1])) for v in ((u, face), way[-1])], fill="#c04020", width=4)
        for lamp in info["lamps"]:
            if lamp["kind"] != "window" and here(lamp["at"][2]):
                (x, y), r = at(*lamp["at"][:2]), 6 + 14 * lamp["much"] ** 0.5
                d.ellipse((x - r, y - r, x + r, y + r), outline="#e08000", width=3)
        for q in info.get("pieces", []):
            if here(q["lo"][2]):
                (x0, y1), (x1, y0) = at(*q["lo"][:2]), at(*q["hi"][:2])
                d.rectangle((x0, y0, x1, y1), outline="#2050c0", width=2)
                if q["does"] == "swings":
                    (hx, hy), t = q["hinge"], math.radians(q["turn"])
                    turn = lambda x, y, hx=hx, hy=hy, t=t: (hx + (x - hx) * math.cos(t) - (y - hy) * math.sin(t), hy + (x - hx) * math.sin(t) + (y - hy) * math.cos(t))
                    o = [turn(*v) for v in ((q["lo"][0], q["lo"][1]), (q["hi"][0], q["lo"][1]), (q["hi"][0], q["hi"][1]), (q["lo"][0], q["hi"][1]))]
                    d.line([at(*v) for v in (*o, o[0])], fill="#2050c0", width=2)
        for name, r in rooms.items():
            x0, y0, x1, y1 = max(rects(r.poly), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            spot = at((x0 + x1) / 2, (y0 + y1) / 2)
            d.text(spot, name, fill="#202020", font=font, anchor="mm")
            d.text((spot[0], spot[1] + 20), f"{sum((c - a) * (e - b) for a, b, c, e in rects(r.poly)):.1f} m2", fill="#605040", font=small, anchor="mm")
        x, y = at(L, -1.0)
        d.line((x, y, x + K, y), fill="#202020", width=4)
        d.text((x + K + 10, y), f"1 m; street below; {('ground floor', 'upper floor')[n]}", fill="#202020", font=small, anchor="lm")
        both.paste(im, (w * n, 0))
    out = ROOT / "out/v5/candles/plan.png"
    both.save(out)
    print("wrote", out.relative_to(ROOT), f"{len(info['solids'])} solids")


main()
