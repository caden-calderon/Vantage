"""A round of the whole scene in one page load: every view of a list photographed as the page is now, and laid out on sheets of six.
usage: uv run scripts/survey.py OUT LIST [NAME ...]    ZOOM=0..1 for all; COLS=2
A line of LIST: NAME HOUSE x,y>x,y,z[@up] : from a place in the house's own metres (x as in tools/plan.py, y into the house from its front, minus the street) toward a point z over its lot;
`street` as HOUSE takes the tile's metres (x,z). @up: height of the floor stood on, for upstairs. Lines with # are left out."""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
LOTS = {o["name"]: o for o in json.loads((ROOT / "plan/plan.json").read_text())["lots"]}


def view(house: str, way: str) -> str:
    way, _, up = way.partition("@")
    a, b = way.split(">")
    x, y = map(float, a.split(","))
    u, v, z = map(float, b.split(","))
    floor = float(up) if up else 0.0 if house == "street" or y < 0 else 0.5
    pitch = math.atan2(z - floor - 1.62, math.hypot(u - x, v - y))
    if house == "street":
        return f"{x},{y},{math.atan2(x - u, y - v):.3f},{pitch:.3f}"
    return f"{house}:{x},{-y},{math.atan2(x - u, v - y):.3f},{pitch:.3f}" + (f",{up}" if up else "")


def main() -> None:
    out, listed, *only = sys.argv[1:]
    folder = ROOT / out
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(n, view(h, w)) for n, h, w in (line.split()[:3] for line in Path(listed).read_text().splitlines() if line.strip() and not line.startswith("#")) if not only or any(n.startswith(o) for o in only)]
    query = "look=wide" + (f"&zoom={os.environ['ZOOM']}" if "ZOOM" in os.environ else "") + os.environ.get("MORE", "")
    subprocess.run(["node", "scripts/shoot.mjs", out, "1280x720", *(f"{n}={os.environ.get('AT', '30')}@{v}" for n, v in jobs)], cwd=ROOT, env={**os.environ, "QUERY": query}, check=False, stdout=subprocess.DEVNULL)
    cols, w, h = int(os.environ.get("COLS", "2")), 960, 540
    done = [(n, folder / f"{n}.png") for n, _ in jobs if (folder / f"{n}.png").exists()]
    for k in range(0, len(done), 6):
        part = done[k:k + 6]
        sheet = Image.new("RGB", (cols * w, (len(part) + cols - 1) // cols * h))
        for i, (n, path) in enumerate(part):
            x, y = i % cols * w, i // cols * h
            sheet.paste(Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
            ImageDraw.Draw(sheet).text((x + 8, y + 6), n, fill="white", stroke_width=2, stroke_fill="black")
        sheet.save(folder / f"sheet_{k // 6:02d}.jpg", quality=92)
    print(f"{len(done)} of {len(jobs)} views, {(len(done) + 5) // 6} sheets in {out}")


if __name__ == "__main__":
    main()
