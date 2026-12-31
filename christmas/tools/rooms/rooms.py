"""Rooms seen through windows, as if everyone had left them a minute ago.

    furnish(a, kind, w, d, h, seed, **options) -> {"name", "triangles"}
    furnish_preset(a, "elm", w, d, h, **changes)       one of the ready rooms in PRESETS, fitted to your size

`a` is a kit Asset; everything goes into a.near in the current frame: x 0..w, y 0 (inner face of the window wall, the viewer stands outside at negative y looking in) to d,
floor z 0, ceiling h. Built here: floor, ceiling, the three walls away from the window, curtains just inside it, and all that stands in the room. NOT the window wall, its frame or glass.
Good sizes: living 4.2..6.2 x 3.8..4.8, kitchen 3.4..4.4 x 3.4..4.2, dining 3.6..4.6 x 3.8..4.6, bedroom and kidsroom 3..4 x 3..3.8, den 4..6.2 x 3.6..5 (h 2.15), hall 2.2..3 x 3.6..4.6.
Lamps carry room=name; bulbs, sounds and an entry in a.rooms come along ("window": [middle in the asset's axes, width, height, sill]).

Every kind takes:
  name       "living"                          name in a.rooms and in lamps' `room`; two rooms of one house need two names
  window     (x, width, height, sill)          the window it is seen through, in the room's own frame; default in the middle, 2.4 x 1.45, sill 0.55. Curtains follow it
  mirror     False                             the whole room the other way round
  wall       cream, rose, sage, blue, mustard, stripes, damask, navy, panel, white, peach      paper or paint
  carpet     beige, rose, green, brown, rust, blue, grey, wood, lino
  curtains   drapes, tied, valance, blinds, none;   drape: colour as #hex
  lights     multi, warm, red, blue, amber     the mini-lights on its tree and garlands
  lit        which lamps burn: names from the kind's list below; default all
living:    layout hearth (tree behind, fire at the right) | window (tree beside the glass) | chimney (fire in the far wall); sofa: floral, rose, sage, plaid, plaid_blue, rust, blue, green, beige, brown, burgundy;
           sofa_style rolled, square, wood; tv static, snowman, tree, fire, blue, off; tree natural, silver, small, ceramic; fire burning, embers, out; stockings 2..5; lit: lamp, second, tv, fire
kitchen:   cabinets oak, white, dark; lamp glass, plain; story baking, letter; lit: lamp, stove
dining:    cloth white, red, green; lit: chandelier, candles, cabinet
bedroom:   quilt patch, stars, plain; tree ceramic, small, none; lit: left, right, tv
kidsroom:  bed single, bunk; tree small, none; theme space, horses, dinosaurs; lit: lamp, night
den:       sofa, tv, console True/False, tree small, silver, none; lit: lamp, tv
hall:      coats 3..6; lit: ceiling, table
Rooms of one house only (tales.py): nest, nursery, teen, foyer (landing: height of its gallery), alone, bench, coats, timer, weekend, bakery, library.
tale:      what a house's story adds to a common room (tales.TALES); without: parts of it left out for that, of cards, coffee, art, photos, candle; paper: all presents in one paper, by number
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from borrow import borrow, put
from drape import fall, shapes
from kit import PLAIN, Asset, Mesh, Tint, srgb
from pictures import drawing, paint, stood
from prints import framed, hang
from things import (
    afghan,
    at,
    ball,
    beanbag,
    bear,
    books,
    candle,
    cells,
    chair,
    cloth_of,
    cookies,
    crumple,
    dim,
    disc,
    doily,
    dome,
    door,
    drape,
    flame_bulb,
    flex,
    glassware,
    glow,
    grained,
    lamp_table,
    level,
    light_bulb,
    milk,
    mug,
    panel,
    patch,
    picture,
    pillow,
    plate,
    present,
    puff,
    quad,
    recorder,
    rod,
    rounded,
    sheets,
    slab,
    slippers,
    sofa,
    star,
    stocking,
    table,
    tablecloth,
    television,
    vase_plant,
    wall,
    window,
)
from trees import ceramic, garland, spray, tree, wreath

WHITE: Tint = (0.62, 0.61, 0.58, 0)
RED, GREEN, CREAM = "#8c1a1c", "#1e4a30", "#d8cdb0"


def _border(ground: str, *signs: str) -> list[Tint]:
    return [srgb(ground, "paper"), *(srgb(s, "paper") for s in signs)]


WALLS: dict[str, dict] = {
    "cream": {"mat": "plaster", "tint": (0.35, 0.315, 0.255, 0)},
    "white": {"mat": "plaster", "tint": (0.4, 0.4, 0.37, 0), "border": _border("#5a7a94", "#c8503c", "#e0d6b8")},
    "peach": {"mat": "plaster", "tint": (0.5, 0.37, 0.29, 0)},
    "rose": {"mat": "wallpaper", "tint": (0.42, 0.32, 0.36, 0), "crown": True},
    "sage": {"mat": "wallpaper", "tint": (0.36, 0.42, 0.33, 0), "border": _border("#7a2f34", "#c8a878", "#5f7048")},
    "blue": {"mat": "plaster", "tint": (0.27, 0.33, 0.42, 0), "border": _border("#c9bfa4", "#7a2f34", "#34507a")},
    "mustard": {"mat": "wallpaper", "tint": (0.5, 0.39, 0.2, 0)},
    "stripes": {"mat": "wallpaper", "tint": (0.46, 0.42, 0.36, 0), "stripe": (0.34, 0.36, 0.33, 0), "crown": True},
    "damask": {"mat": "wallpaper_small", "tint": (0.47, 0.41, 0.34, 0), "rail": (0.42, 0.41, 0.38, 0), "crown": True},
    "slate": {"mat": "plaster", "tint": (0.24, 0.31, 0.41, 0), "crown": True},
    "bare": {"mat": "plaster", "tint": (0.42, 0.41, 0.36, 0)},
    "navy": {"mat": "plaster", "tint": (0.055, 0.1, 0.27, 0)},
    "green": {"mat": "plaster", "tint": (0.27, 0.35, 0.27, 0), "border": _border("#8a8468", "#5a6a48", "#b0a888")},
    "panel": {"mat": "panelling", "tint": (0.5, 0.47, 0.42, 0), "base": (0.16, 0.1, 0.06, 0)},
}
FLOORS: dict[str, tuple[str, Tint]] = {
    "beige": ("carpet", (0.46, 0.45, 0.43, 0)), "rose": ("carpet", (0.46, 0.33, 0.33, 0)), "green": ("carpet", (0.17, 0.27, 0.2, 0)), "brown": ("carpet", (0.17, 0.12, 0.085, 0)),
    "rust": ("carpet", (0.42, 0.2, 0.1, 0)), "blue": ("carpet", (0.2, 0.26, 0.38, 0)), "grey": ("carpet", (0.32, 0.35, 0.4, 0)), "wood": ("oak", (0.42, 0.36, 0.3, 0)), "lino": ("linoleum", (0.5, 0.47, 0.42, 0)),
}

PRESETS: dict[str, dict[str, Any]] = {
    # The real one, and its neighbours. size: w, d, h they were composed for.
    "elm": {"kind": "living", "size": (4.8, 4.4, 2.44), "seed": 11},
    "rose": {"kind": "living", "size": (4.6, 4.2, 2.44), "seed": 12, "layout": "window", "wall": "rose", "carpet": "rose", "sofa": "blue", "sofa_style": "rolled", "lights": "warm", "tv": "off", "drape": "#8a5a5c", "curtains": "tied"},
    "stone": {"kind": "living", "size": (5.0, 4.4, 2.44), "seed": 13, "layout": "chimney", "wall": "sage", "carpet": "green", "sofa": "plaid", "sofa_style": "wood", "tv": "fire", "curtains": "drapes", "drape": "#5a6a4a", "stockings": 5},
    "silver": {"kind": "living", "size": (4.4, 4.0, 2.44), "seed": 14, "layout": "window", "mirror": True, "wall": "mustard", "carpet": "rust", "sofa": "brown", "sofa_style": "square", "tree": "silver", "lights": "blue", "tv": "blue", "curtains": "drapes", "drape": "#a87838"},
    "widow": {"kind": "living", "size": (4.2, 3.8, 2.44), "seed": 15, "layout": "hearth", "mirror": True, "wall": "stripes", "carpet": "blue", "sofa": "rose", "sofa_style": "rolled", "tree": "ceramic", "tv": "snowman", "fire": "embers", "stockings": 2, "curtains": "tied", "drape": "#c8c0b0"},
    "oak": {"kind": "kitchen", "size": (4.0, 3.7, 2.44), "seed": 21},
    "white": {"kind": "kitchen", "size": (3.8, 3.6, 2.44), "seed": 22, "mirror": True, "wall": "blue", "cabinets": "white", "lamp": "plain", "story": "letter", "carpet": "lino"},
    "ten": {"kind": "dining", "size": (4.4, 4.4, 2.44), "seed": 31},
    "green": {"kind": "dining", "size": (4.0, 4.2, 2.44), "seed": 32, "mirror": True, "wall": "stripes", "carpet": "wood", "cloth": "green", "curtains": "drapes", "drape": "#7a2f34", "lit": ("candles", "cabinet")},
    "quilt": {"kind": "bedroom", "size": (3.8, 3.6, 2.44), "seed": 41},
    "guest": {"kind": "bedroom", "size": (3.6, 3.4, 2.44), "seed": 42, "mirror": True, "wall": "peach", "carpet": "green", "quilt": "stars", "tree": "small", "lit": ("left",), "curtains": "tied", "drape": "#5a7a94"},
    "space": {"kind": "kidsroom", "size": (3.6, 3.4, 2.44), "seed": 51},
    "bunk": {"kind": "kidsroom", "size": (3.6, 3.4, 2.44), "seed": 52, "mirror": True, "wall": "white", "carpet": "beige", "bed": "bunk", "theme": "dinosaurs", "curtains": "blinds", "lit": ("night", "lamp")},
    "horses": {"kind": "kidsroom", "size": (3.4, 3.4, 2.44), "seed": 53, "wall": "peach", "carpet": "rose", "theme": "horses", "curtains": "tied", "drape": "#b06a78", "lights": "warm"},
    "den": {"kind": "den", "size": (5.0, 4.2, 2.15), "seed": 61},
    "den2": {"kind": "den", "size": (4.6, 4.0, 2.15), "seed": 62, "mirror": True, "carpet": "rust", "sofa": "rust", "sofa_style": "square", "tv": "snowman", "console": False, "tree": "silver", "lit": ("tv",), "lights": "amber"},
    "hall": {"kind": "hall", "size": (2.8, 4.2, 2.44), "seed": 71},
    "hall2": {"kind": "hall", "size": (2.6, 4.0, 2.44), "seed": 72, "mirror": True, "wall": "stripes", "carpet": "green", "coats": 3, "lights": "multi", "lit": ("table",)},
    # Rooms of one house, at the size they have there, and the common ones with their stories
    "nest": {"kind": "nest", "size": (4.4, 4.2, 2.44), "seed": 12}, "nursery": {"kind": "nursery", "size": (3.35, 3.3, 2.44), "seed": 91, "window": (1.3, 1.12, 1.35, 0.78)},
    "teen": {"kind": "teen", "size": (4.05, 3.3, 2.42), "seed": 92, "window": (2.25, 1.75, 1.35, 0.85)}, "foyer": {"kind": "foyer", "size": (3.5, 4.0, 5.1), "seed": 93, "window": (1.75, 1.7, 2.15, 2.85)},
    "alone": {"kind": "alone", "size": (3.5, 3.9, 2.44), "seed": 97, "window": (1.65, 1.7, 1.4, 0.7)}, "bench": {"kind": "bench", "size": (3.05, 3.4, 2.44), "seed": 98, "window": (1.25, 1.1, 1.5, 0.62)},
    "coats": {"kind": "coats", "size": (2.5, 3.4, 2.44), "seed": 99, "window": (1.3, 1.4, 1.0, 1.0)}, "timer": {"kind": "timer", "size": (3.3, 3.2, 2.4), "seed": 94, "window": (1.45, 1.1, 0.95, 1.05)},
    "weekend": {"kind": "weekend", "size": (4.85, 3.7, 2.44), "seed": 100, "window": (2.35, 2.5, 1.35, 0.62)}, "bakery": {"kind": "bakery", "size": (2.6, 3.1, 2.44), "seed": 96, "window": (1.3, 0.8, 1.1, 0.95)},
    "library": {"kind": "library", "size": (4.95, 4.2, 2.44), "seed": 95, "window": (2.35, 3.4, 1.52, 0.62)},
    "untangle": {"kind": "den", "size": (6.0, 4.2, 2.3), "seed": 11, "wall": "panel", "tv": "weather", "tale": "untangle"}, "bicycle": {"kind": "den", "size": (5.1, 4.0, 2.08), "seed": 61, "tv": "game", "tree": "none", "wall": "blue", "carpet": "grey", "curtains": "none", "tale": "bicycle"},
}
OPTIONS = {
    "": {"name", "window", "mirror", "wall", "carpet", "curtains", "drape", "lights", "lit", "tale", "without", "paper"},
    "living": {"layout", "sofa", "sofa_style", "tv", "tree", "fire", "stockings"}, "kitchen": {"cabinets", "lamp", "story"}, "dining": {"cloth"}, "bedroom": {"quilt", "tree"},
    "kidsroom": {"bed", "tree", "theme"}, "den": {"sofa", "sofa_style", "tv", "console", "tree"}, "hall": {"coats"},
    "nest": {"tv"}, "nursery": set(), "teen": {"show"}, "foyer": {"landing"}, "alone": set(), "bench": set(), "coats": set(), "timer": set(), "weekend": set(), "bakery": set(), "library": {"fire"},
}
KINDS = tuple(k for k in OPTIONS if k)


class Room:
    """What the builders of one room share: its size, its options, its dice."""

    def __init__(self, a: Asset, w: float, d: float, h: float, seed: int, o: dict[str, Any]) -> None:
        self.a, self.p, self.w, self.d, self.h, self.o = a, a.near, w, d, h, o
        self.rng, self.name, self.seed = np.random.default_rng(seed), str(o["name"]), seed

    def __call__(self, key: str, default: Any = None) -> Any:
        return self.o.get(key, default)

    def lit(self, lamp: str) -> bool:
        return self.o.get("lit") is None or lamp in self.o["lit"]

    def has(self, part: str) -> bool:
        """False for what a story has taken out."""
        return part not in (self.o.get("without") or ())

    @contextmanager
    def on(self, side: str, along: float, z: float = 0, out: float = 0) -> Iterator[Mesh]:
        """On a wall: along is x for the back wall, the distance from the window for the left and right ones; out is how far off it."""
        where, yaw = {"back": ((along, self.d - out, z), 0), "left": ((out, along, z), 90), "right": ((self.w - out, along, z), -90)}[side]
        with at(self.p, where, yaw) as p:
            yield p

    def shell(self, wall_: str, floor: str, back: tuple = (), left: tuple = (), right: tuple = (), ceiling: Tint = (0.4, 0.4, 0.37, 0)) -> None:
        """holes in each wall as things.wall takes them, `right` counted from the window too."""
        p, w, d, h = self.p, self.w, self.d, self.h
        style = WALLS[self("wall") or wall_]
        mat, tint = FLOORS[self("carpet") or floor]
        # The floor is darker by the walls, where nobody walks and the pile stands up.
        cells(p, lambda u, v: np.c_[u * w, v * d, u * 0], 3, 3, mat, lambda i, j: dim(tint, 1.06 if i == 1 else 0.94), False)
        p.poly([(0, 0, h), (0, d, h), (w, d, h), (w, 0, h)], "plaster", ceiling)
        with at(p, (0, d, 0)):
            wall(p, w, h, style, back)
        with at(p, (0, 0, 0), 90):
            wall(p, d, h, style, left)
        with at(p, (w, d, 0), -90):
            wall(p, d, h, style, tuple((d - b, z0, d - x, z1) for x, z0, b, z1 in right))

    def dress(self, kind: str, colour: str) -> None:
        """Curtains inside the window one looks through. They hang over the edges of the glass, so that the room has a frame of its own."""
        kind, colour = self("curtains") or kind, self("drape") or colour
        if kind == "none":
            return
        cx, ww, wh, sill = self.o["window"]
        p, top = self.p, min(self.h - 0.05, sill + wh + 0.1)
        x0, x1, t = cx - ww / 2, cx + ww / 2, srgb(colour, "curtain")
        with at(p, (0, 0.11, 0)):
            if kind in ("drapes", "tied"):
                for s, a, b in ((-1, x0 - 0.22, x0 + ww * 0.06), (1, x1 - ww * 0.06, x1 + 0.22)):
                    drape(p, a, b, max(0.06, sill - 0.4), top, "curtain", t, 4, 0.032, 0.42 if kind == "tied" else 0, s)
                rod(p, x0 - 0.2, x1 + 0.2, top + 0.01, srgb("#a87c34", "metal"))
            elif kind == "valance":
                n = max(8, round(ww / 0.16))
                drape(p, x0 - 0.08, x1 + 0.08, sill + wh * 0.84, top, "curtain", t, n, 0.02, hem=srgb("#a83a34", "curtain"), rows=3)
            elif kind == "blinds":  # drawn up two thirds, never level
                for i in range(12):
                    z = sill + wh * 0.985 - i * 0.03
                    lean = 0.06 * min(1, i / 8)
                    p.poly([(x0, -0.03, z - 0.006 - lean * i / 12), (x1, -0.03, z - 0.006), (x1, -0.008, z), (x0, -0.008, z - lean * i / 12)][::-1], "trim", (0.55, 0.54, 0.5, 0))
                p.box((x0 + 0.1, -0.03, sill + wh * 0.5), (x0 + 0.104, -0.026, sill + wh), "trim", skip="bt")

    def xmas(self, x: float, y: float, kind: str, big: float = 1.0, skirt: str = "#8c1c20", z: float = 0, **k: Any) -> None:
        """The tree, by its kind; it turns its better side to the window."""
        cx = self.o["window"][0]
        seen = math.degrees(math.atan2(-1.2 - y, cx - x))
        with at(self.p, (x, y, z)):
            lights = self("lights", "multi")
            if kind == "ceramic":
                ceramic(self.a, self.name, self.rng)
            elif kind == "silver":  # aluminium, 1964, brought down from the attic every year since
                tree(self.a, self.name, self.rng, **({"h": 1.75 * big, "r": 0.5 * big, "green": (0.95, 0.97, 1.0, 0), "mat": "tinsel", "fronds": 210, "lights": lights, "minis": 40, "c7": 22, "balls": 44, "tinsel": 0, "skirt": skirt, "seen": seen, "lean": 0.5, "odd": False,
                                                      "dyes": ("#23407e", "#2f6a9a", "#b7b9c0", "#23407e") if lights == "blue" else ("#a81418", "#b8862c")} | k))
                q = math.radians(seen)  # its spotlight on the floor, with the wheel of coloured glass long since broken
                self.a.lamp("figure", (0.85 * math.cos(q) * big, 0.85 * math.sin(q) * big, 0.22), 0.1, (0.55, 0.6, 1.0) if lights == "blue" else (1, 0.5, 0.2), 0.05, self.name)
            elif kind == "small":  # out of a box, sparse, on a table
                tree(self.a, self.name, self.rng, **({"h": 0.72 * big, "r": 0.24 * big, "fronds": 44, "lights": lights, "minis": 26, "c7": 7, "balls": 22, "tinsel": 0, "skirt": "", "stand": 0.06, "seen": seen, "lean": 2.5} | k))
            else:
                tree(self.a, self.name, self.rng, **({"h": min(self.h - 0.12, 2.18) * big, "r": 0.82 * big, "lights": lights, "minis": 52, "c7": 28, "seen": seen, "skirt": skirt, "strands": 46} | k))

    def gifts(self, spots: list[tuple[float, float, int]], small: float = 1.0, papers: int = 0) -> None:
        """A pile: (x, y, how many on top of each other), big ones below, none quite square on the next."""
        r, n, one = self.rng, papers, self("paper")
        for x, y, stack in spots:
            w, d, z = float(r.uniform(0.3, 0.46)) * small, float(r.uniform(0.24, 0.33)) * small, 0.0
            for k in range(stack):
                h = float(r.uniform(0.09, 0.17) if k else r.uniform(0.15, 0.3)) * small
                with at(self.p, (x + float(r.uniform(-0.02, 0.02)) * k, y, z), float(r.uniform(-24, 24))):
                    present(self.p, w, d, h, r, n if one is None else one, bow=k == stack - 1, pattern="" if one is None else "plain")
                z += h + (0.003 if k < stack - 1 else 0)
                w, d, n = w * float(r.uniform(0.66, 0.84)), d * float(r.uniform(0.7, 0.9)), n + 1


# --- Pieces that need lamps as well as shapes

def fireplace(c: Room, wide: float = 1.5, brick: str = "brick", fire: str = "burning", stockings: int = 3, over: str = "wreath", hearth: float = 0.42, breast: bool = True) -> None:
    """Against a wall at y 0. Chimney breast to the ceiling, raised hearth, oak mantel with all that lies on it."""
    p, a, rng, h = c.p, c.a, c.rng, c.h
    x, y, t = wide / 2, -0.34, (0.56, 0.5, 0.45, 0)
    ow, z0, z1 = 0.42, 0.3, 0.98
    top = h if breast else 1.3
    for x0, zz0, x1, zz1 in ((-x, 0, -ow, top), (ow, 0, x, top), (-ow, z1, ow, top), (-ow, 0, ow, z0)):
        quad(p, x0, zz0, x1, zz1, brick, t, y)
    p.poly([(-x, 0, 0), (-x, y, 0), (-x, y, top), (-x, 0, top)], brick, t)
    p.poly([(x, y, 0), (x, 0, 0), (x, 0, top), (x, y, top)], brick, t)
    n = 11  # a course standing on end over the opening, each a little out of line, mortar between them
    quad(p, -ow - 0.045, z1 - 0.004, ow + 0.045, z1 + 0.175, "concrete", (0.42, 0.38, 0.33, 0), y - 0.002)
    for i in range(n):
        x0, w = -ow - 0.04 + (2 * ow + 0.08) * i / n, (2 * ow + 0.08) / n
        out = 0.007 + 0.003 * math.sin(i * 2.7)
        p.box((x0 + 0.005, y - out, z1 - 0.004), (x0 + w - 0.005, y, z1 + 0.168 + 0.003 * math.sin(i * 1.9)), brick, dim(t, 0.82 + 0.16 * math.sin(i * 3.7)), skip="k")
    soot, b, back = np.array((0.09, 0.075, 0.07)), -0.03, 0.33
    glows = 1.9 if fire == "burning" else 1.0  # low down it is burnt clean and lit, higher up black
    v = np.array([(-ow, y, z0), (-back, b, z0), (back, b, z0), (ow, y, z0), (-ow, y, z1), (-back, b - 0.05, z1), (back, b - 0.05, z1), (ow, y, z1)])
    ink = np.c_[np.outer([0.5, 0.55 * glows, 0.55 * glows, 0.5, 0.18, 0.08, 0.08, 0.18], soot), np.zeros(8)]
    p.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)], "brick_old", ink)
    p.add(v, [(0, 3, 2, 1), (4, 5, 6, 7)], "brick_old", ink)
    p.box((-x - 0.08, y - hearth, 0), (x + 0.08, y, z0 - 0.06), brick, dim(t, 0.95), skip="bk")
    p.bevel_box((-x - 0.1, y - hearth - 0.02, z0 - 0.06), (x + 0.1, y, z0), 0.008, "concrete" if brick != "brick" else "brick_tan", (0.4, 0.38, 0.36, 0) if brick != "brick" else dim(t, 0.85))
    burning(p, y, z0, fire, c.seed + 5)
    if fire == "burning":
        rng.random(52)  # dice the old flames threw: whatever stands after them keeps its place
    if fire != "out" and c.lit("fire"):
        a.lamp("fire", (0, y - 0.03, z0 + 0.24), 0.2 if fire == "burning" else 0.04, (1, 0.3, 0.05), 0.12, c.name)
    # Tools on the hearth
    if hearth > 0.3:
        with at(p, (x - 0.02, y - 0.17, z0)):
            brass = srgb("#a87c34", "chrome")
            p.lathe([(0.0005, 0.0), (0.09, 0.0), (0.09, 0.008), (0.07, 0.02), (0.014, 0.03), (0.009, 0.05), (0.009, 0.6), (0.02, 0.615), (0.024, 0.64), (0.014, 0.665), (0.0005, 0.67)], "chrome", 10, tint=brass)
            p.tube([(-0.075, -0.03, 0.585), (0.0, -0.012, 0.59), (0.075, -0.03, 0.585)], 0.005, "chrome", 4, brass)
            for sx in (-1, 0, 1):
                p.tube([(sx * 0.06, -0.034, 0.6), (sx * 0.062, -0.034, 0.5), (sx * 0.065, -0.035, 0.12)], [0.009, 0.005, 0.005], "chrome", 5, brass)
            with at(p, (-0.065, -0.036, 0.04), pitch=0):  # shovel
                p.grid(lambda u, v: np.c_[-0.036 + 0.072 * u, 0.016 * np.sin(u * math.pi), 0.1 * v + 0.012 * np.sin(u * math.pi) * (1 - v)], 3, 2, "chrome", brass)
            p.lathe([(0.026, 0.02), (0.03, 0.05), (0.02, 0.11), (0.007, 0.135)], "wool", 8, (0.065, -0.035, 0), (0.3, 0.22, 0.12, 0))
            p.tube([(0.0, -0.035, 0.14), (0.0, -0.035, 0.1), (0.018, -0.035, 0.09)], 0.005, "chrome", 4, brass)
    # The mantel, on a moulding
    mz, my = 1.32, y - 0.2
    oak: Tint = (0.42, 0.34, 0.28, 0)
    p.bevel_box((-x - 0.08, my, mz), (x + 0.08, y + 0.02, mz + 0.07), 0.012, "oak", oak)
    prof = [(y - 0.002, mz - 0.085), (y - 0.022, mz - 0.08), (y - 0.03, mz - 0.055), (y - 0.07, mz - 0.03), (y - 0.11, mz - 0.018), (y - 0.112, mz + 0.002)]
    m = len(prof)
    v = np.array([(s * (x + 0.02 + (y - py) * 0.4), py, pz) for s in (-1, 1) for py, pz in prof])
    p.add(v, [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], "oak", dim(oak, 0.9), smooth=True)
    for s in (-1, 1):
        e = [(s * (x + 0.02 + (y - py) * 0.4), py, pz) for py, pz in prof] + [(s * (x + 0.02), y, mz)]
        p.poly(e[:: 1 if s < 0 else -1], "oak", dim(oak, 0.8))
    n = 11
    pts = [(-x - 0.1 + (wide + 0.2) * i / (n - 1), my + 0.012, mz + 0.098 - 0.02 * abs(math.sin(i * math.pi / 5 * 1.5))) for i in range(n)]  # it lies along the front edge
    garland(a, rng, pts, c("lights", "warm") if c("lights") != "multi" else "warm", bows=(0.0, 0.5, 1.0), thick=0.06)
    alike = c("tale") == "matching"  # there they were bought by the set; anywhere else each was somebody's own
    dyes = [srgb(k, "wool") for k in ("#6e1014", "#c0ae8c", "#17452a", "#24406e", "#9a6a20")]
    cuffs = [srgb(k, "wool") for k in ("#e8e0d0", "#7e1416", "#d8c89a", "#e0d8c8", "#5a1c18")]
    bands = {1: srgb("#7e1416", "wool"), 3: srgb("#c8bca0", "wool")}
    left = stockings // 2 if fire == "burning" and stockings > 1 else 0
    slots = [-x * 0.8 + 1.38 * x * (i / max(1, stockings - 1)) for i in range(stockings)]
    if left:  # nobody hangs wool over a fire that burns: they went to the sides, close together
        slots = [*np.linspace(-x + 0.07, max(-ow - 0.14, -x + 0.07), max(left, 2))[-left:], *np.linspace(ow + 0.09, max(x - 0.09, ow + 0.26), stockings - left)]
    for i in range(stockings):
        with at(p, (slots[i] + float(rng.uniform(-0.03, 0.03)) * (0.3 if left else 1), my - 0.004 - (0.03 * (i % 2) if left else 0), mz - 0.012), roll=float(rng.uniform(-4, 4))):
            p.tube([(-0.045, 0.0, 0.05), (-0.045, -0.012, 0.045), (-0.045, -0.016, 0.02), (-0.045, -0.026, 0.008), (-0.045, -0.032, 0.02)], 0.0032, "chrome", 5, srgb("#a87c34", "chrome"))  # a brass hook over the edge
            with at(p, (0, -0.004, -0.012)):
                tall, n_ = float(rng.uniform(0.36, 0.44)), 0 if alike else (i + c.seed) % 5
                stocking(p, dyes[n_], cuffs[n_], tall=tall if not left else 0.76 * tall + 0.02 * (-1) ** i, full=0.0 if i == stockings - 1 else 0.8, stripes=bands.get(n_), cane=i in (0, 2) and i < stockings - 1)
    with at(p, (0, y - 0.09, mz + 0.07)):
        for k, tall in ((-0.62, 0.2), (-0.5, 0.13), (0.55, 0.16)):
            with at(p, (k * wide / 1.5, 0, 0)):
                p.lathe([(0.035, 0), (0.034, 0.009), (0.012, 0.02), (0.017, 0.032), (0.015, 0.043)], "chrome", 9, tint=srgb("#a87c34", "chrome"))
                with at(p, (0, 0, 0.035)):
                    candle(a, c.name, tall, 0.012, srgb("#b01418", "plastic") if k < 0 else srgb("#c8bca0", "plastic"), lit=k != -0.5)
        put(p, borrow("clock_mantel"), (0.1, 0.02, 0), 0, 0.9)
        a.sound("clock", (0.1, 0, 0.1))
        with at(p, (-0.28, 0.0, 0), 14):
            stood(p, 0.15, 0.2, "family", rng, "metal", srgb("#a8843c", "metal"), 0.013)
    if over == "wreath":
        with at(p, (0, y - 0.05, mz + 0.56)):
            wreath(a, rng, 0.24, "warm")
    elif over == "mirror":
        put(p, borrow("mirror"), (0, y - 0.02, mz + 0.16), 0, 1.0)
    else:
        with at(p, (0, y, mz + 0.55)):
            picture(p, 0.8, 0.55, over, rng, "metal", srgb("#8a6a30", "metal"), 0.06)


def tv_centre(c: Room, wide: float = 1.45, tall: float = 1.72, on: str = "snowman", top: bool = True, tint: Tint = PLAIN) -> None:
    """The oak entertainment centre: the set in its bay, tapes, books, the recorder blinking 12:00. Back at y 0."""
    p, a, rng = c.p, c.a, c.rng
    deep, x, side = -0.52, wide / 2, 0.36
    m = -x + side
    for x0, x1 in ((-x, -x + 0.025), (m - 0.0125, m + 0.0125), (x - 0.025, x)):
        p.box((x0, deep, 0), (x1, 0, tall), "oak", tint, skip="kb")
    p.bevel_box((-x - 0.025, deep - 0.028, tall), (x + 0.025, 0, tall + 0.045), 0.009, "oak", dim(tint, 1.08))
    p.box((-x - 0.012, deep - 0.012, tall - 0.028), (x + 0.012, 0, tall), "oak", dim(tint, 0.9), skip="kt")  # a moulding under its top
    quad(p, -x, 0.5, x, tall, "walnut", (0.34, 0.27, 0.22, 0), -0.03)
    p.box((-x, deep + 0.01, 0), (x, deep + 0.02, 0.07), "oak", dim(tint, 0.6), skip="kblr")
    level(p, -x, deep, x, 0, 0.56, "oak", tint)
    quad(p, -x, 0.07, x, 0.56, "oak", dim(tint, 0.85), deep + 0.012)
    n = 4
    for i in range(n):
        x0 = -x + 0.02 + (wide - 0.04) * i / n
        panel(p, x0 + 0.006, 0.09, x0 + (wide - 0.04) / n - 0.006, 0.54, "oak", tint, knob=1 if i % 2 == 0 else -1, y=deep + 0.012)
    for z in (0.93, 1.3):
        p.box((-x + 0.025, deep + 0.03, z), (m - 0.0125, -0.03, z + 0.02), "oak", tint, skip="klr")
    with at(p, (0, deep + 0.06, 0.56)):
        books(p, -x + 0.04, m - 0.03, rng, tapes=True)
    with at(p, (0, deep + 0.08, 0.95)):
        books(p, -x + 0.04, m - 0.03, rng, 0.28)
    with at(p, ((-x + m) / 2, deep + 0.15, 1.32), 10):
        stood(p, 0.17, 0.22, "family", rng, "metal", srgb("#a8843c", "metal"), 0.014)
    # The set, and the recorder under it
    mid, room_ = (m + x) / 2, x - m
    p.box((m, deep + 0.02, 0.7), (x - 0.02, -0.03, 0.72), "oak", tint, skip="klr")
    with at(p, (mid, deep + 0.07, 0.565)):
        recorder(p)
    with at(p, (mid, deep + 0.05, 0.72)):
        television(a, c.name, room_ * 0.9, on, much=0.11, deep=0.43)
    z = 0.72 + room_ * 0.9 * 0.8 + 0.06
    if z < tall - 0.1:
        p.box((m, deep + 0.03, z), (x - 0.02, -0.03, z + 0.02), "oak", tint, skip="klr")
        if tall - z > 0.2:
            with at(p, (0, deep + 0.08, z + 0.02)):
                books(p, m + 0.03, x - 0.1, rng, min(0.26, tall - z - 0.06), tapes=tall - z < 0.27)
    if top:
        with at(p, (-x + 0.22, deep + 0.13, tall + 0.045)):
            vase_plant(p, rng, "fern", srgb("#c8bca0", "plastic"), 1.15)
        for i, (hx, hue) in enumerate(((0.12, "#d8c8a8"), (0.33, "#8a3a30"), (0.52, "#c8b890"))):  # the little lit village
            with at(p, (hx, deep + 0.2 + 0.05 * (i % 2), tall + 0.045), (-14, 8, 20)[i]):
                cottage(p, 0.9 + 0.15 * (i == 1), hue)
        a.lamp("figure", (0.3, deep - 0.02, tall + 0.13), 0.025, (1, 0.5, 0.16), 0.06, c.name)


def cottage(p: Mesh, k: float, hue: str) -> None:
    """A china house with a bulb in it: glazed, snow thick on its roof and lying round it, light in windows with bars, a chimney."""
    t = srgb(hue, "glaze")
    with at(p, scale=k):
        n = 32  # the snow it stands in, not cut with a cup
        t_ = np.arange(n + 1) / n * 2 * math.pi
        edge = 1 + 0.035 * np.sin(3 * t_ + 1) + 0.02 * np.sin(7 * t_)
        p.add(np.vstack([np.c_[q * edge * np.cos(t_), q * edge * np.sin(t_), np.full(n + 1, z)] for q, z in ((0.086, 0.0), (0.089, 0.003), (0.086, 0.0075), (0.076, 0.0105), (0.0005, 0.0115))]), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)], "glaze", (1, 1, 1, 0), smooth=True)
        p.bevel_box((-0.06, -0.045, 0), (0.06, 0.045, 0.082), 0.004, "glaze", t)
        for y, turn in ((-0.045, 1), (0.045, -1)):
            p.poly([(-0.058, y, 0.08), (0.058, y, 0.08), (0, y, 0.134)][::turn], "glaze", t)
        for s in (-1, 1):  # a roof as thick as icing, its eaves round
            q = [(0.074, 0.062), (0.078, 0.071), (0.07, 0.08), (0.036, 0.116), (0.0, 0.151)]
            v = np.array([(s * a, y, z) for y in (-0.057, 0.052) for a, z in q])
            f = [(i, 5 + i, 6 + i, 1 + i)[::s] for i in range(4)]
            p.add(v, f, "glaze", (1, 1, 1, 0), smooth=True)
            p.poly([(s * 0.074, -0.057, 0.062), (s * 0.078, -0.057, 0.071), (s * 0.07, -0.057, 0.08), (0, -0.057, 0.151), (0, -0.057, 0.13)][::s], "glaze", (0.95, 0.95, 0.95, 0))
        p.box((0.022, 0.0, 0.11), (0.042, 0.02, 0.165), "glaze", dim(srgb("#8a4a38", "glaze"), 1), skip="b")
        p.bevel_box((0.019, -0.003, 0.162), (0.045, 0.023, 0.172), 0.004, "glaze", (1, 1, 1, 0))
        for x, z in ((-0.035, 0.03), (0.035, 0.03), (0, 0.082)):
            for i in range(2):
                quad(p, x - 0.013 + 0.0145 * i, z, x - 0.0015 + 0.0145 * i, z + 0.028, "lit", glow("#ffb040", 3.4 - 0.8 * (x > 0)), -0.0462)
        p.poly([(-0.011, -0.0465, 0.004), (0.011, -0.0465, 0.004), (0.011, -0.0465, 0.034), (0, -0.0465, 0.043), (-0.011, -0.0465, 0.034)], "glaze", srgb("#4a2a18", "glaze"))


def cards(c: Room, wide: float, n: int = 9) -> None:
    """Christmas cards over a string on a wall at y 0."""
    p, rng = c.p, c.rng
    sag = lambda x: -0.12 * (1 - (2 * x / wide) ** 2)
    p.tube([(x, -0.008, sag(x)) for x in np.linspace(-wide / 2, wide / 2, 15)], 0.002, "cloth_plain", 6, srgb("#7a1c20", "cloth_plain"), caps=False)
    for i in range(n):
        x = -wide / 2 + wide * (i + 0.6) / n + float(rng.uniform(-0.02, 0.02))
        w, h = (0.1, 0.14) if rng.random() < 0.6 else (0.14, 0.1)
        ground, sign = (("#c9c2b0", "#1e4a30"), ("#8c1a1c", "#d8c890"), ("#24406e", "#d8dce4"), ("#1e4a30", "#c8a850"), ("#d8d2c4", "#a01c20"))[int(rng.integers(5))]
        with at(p, (x, -0.012, sag(x)), roll=float(rng.uniform(-6, 6)), pitch=-6):
            quad(p, -w / 2, -h, w / 2, 0, "paper", srgb(ground, "paper"))
            if i % 2:
                p.poly([(-w * 0.28, -0.0015, -h * 0.85), (w * 0.28, -0.0015, -h * 0.85), (0, -0.0015, -h * 0.2)], "paper", srgb(sign, "paper"))
            else:
                with at(p, (0, -0.0015, -h * 0.5)):
                    star(p, w * 0.3, "paper", srgb(sign, "paper"))


def coffee_things(c: Room, wide: float, z: float) -> None:
    """On the low table: the plate and the glass left out for him, a doily, the remote, a letter."""
    p, rng = c.p, c.rng
    with at(p, (0, 0, z)):
        with at(p, (0.05, 0, 0)):
            doily(p, 0.21, 0.002, 1.3, 24)
        with at(p, (0.1, -0.03, 0.003), scale=1.2):
            cookies(p, rng, 5)
        with at(p, (0.33, 0.03, 0), scale=1.25):
            milk(p)
        with at(p, (-wide * 0.33, -0.07, 0), 24):
            p.bevel_box((-0.026, -0.09, 0), (0.026, 0.09, 0.022), 0.006, "plastic", srgb("#1c1c20", "plastic"))
            for i in range(10):
                level(p, -0.017 + 0.013 * (i % 3), -0.06 + 0.026 * (i // 3), -0.009 + 0.013 * (i % 3), -0.045 + 0.026 * (i // 3), 0.0226, "plastic", srgb("#8a8a90" if i else "#b02820", "plastic"))
        with at(p, (-0.13, -0.1, 0.003), -16):  # Dear Santa, in crayon
            level(p, -0.07, -0.1, 0.07, 0.1, 0, "paper", (1, 0.97, 0.88, 0))
            for i in range(5):
                level(p, -0.05, 0.06 - 0.028 * i, 0.05 - 0.02 * ((i * 3) % 4), 0.066 - 0.028 * i, 0.001, "paper", srgb("#a02020" if i == 0 else "#28407a", "paper"))


def armchair(c: Room, dye: tuple[float, float, float], thrown: str = "", blanket: tuple[str, ...] = ()) -> None:
    """thrown: a cardigan of that colour over its left arm. blanket: colours of a small crocheted one, over its back and seat."""
    p = c.p
    first = len(p.faces)
    put(p, borrow("armchair"), dye=dye, dull=0.4)
    on = range(first, len(p.faces))
    if thrown:
        t = srgb(thrown, "wool")
        k = lambda u, v: np.c_[0.02 + 0.66 * u, -0.27 + 0.4 * v + 0.03 * np.sin(u * 4), 0.76 + 0.03 * np.sin(v * 5) - 0.2 * np.clip(u - 0.8, 0, 1)]
        y, rest = over(p, k, 13, 9, on, seed=2)
        rib = lambda i, j: dim(t, 0.72) if i in (0, 12) or j == 8 else dim(t, 1.0 if (i + j) % 2 else 0.93)
        sheets(p, y, rest, "wool", rib)
        q = y[7, 9:]  # a sleeve that hangs down beside it, cuff turned back
        x, yy, z = next((e for e in q[::-1] if e[2] > 0.235), q[0])  # from as low as it can start and still hang clear of the floor
        z = max(float(z), 0.235)
        p.tube([(x - 0.012, yy - 0.05, z + 0.12), (x + 0.012, yy - 0.055, z + 0.03), (x + 0.014, yy - 0.06, z - 0.1), (x + 0.008, yy - 0.05, z - 0.19)], [0.024, 0.032, 0.029, 0.026], "wool", 9, dim(t, 0.95), caps=False)
        p.lathe([(0.0005, 0.004), (0.026, 0.0), (0.03, 0.006), (0.0305, 0.036), (0.027, 0.04)], "wool", 9, (x + 0.007, yy - 0.05, z - 0.2), dim(t, 0.72))
    if blanket:
        dyes = [srgb(b, "wool") for b in blanket]
        k = lambda u, v: np.c_[0.24 - 0.48 * u + 0.05 * v, 0.36 - 0.3 * v - 0.42 * np.clip(v - 0.45, 0, 1), 1.12 - 0.2 * v - 0.3 * np.clip(v - 0.5, 0, 1)]
        y, rest = over(p, k, 12, 20, on, slack=1.0, seed=3)
        sheets(p, y, rest, "wool", lambda i, j: dyes[0] if i % 3 == 2 or j % 3 == 2 else dyes[1 + (i // 3 + j // 3) % (len(dyes) - 1)])


def over(p: Mesh, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, on: range, slack: float = 1.02, seed: int = 0, seconds: float = 1.5, stiff: float = 0.15,
         pins: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lets a cloth fall from start(u, v) on faces built before it. Gives where its corners lie and its own flat metres."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    along, down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[nv // 2], axis=0), axis=1))], np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, nu // 2], axis=0), axis=1))]
    rest = np.stack(np.meshgrid(along * slack, down * slack), -1)
    corners, faces = shapes(p, on)
    if np.linalg.det(p.frames[-1][:3, :3]) < 0:  # in a room built the other way round they come back inside out
        faces = [f[::-1] for f in faces]
    held = np.zeros(u.shape, bool) if pins is None else np.asarray(pins(u, v), bool)
    return fall(q, rest, held, onto=(corners, faces), floor=0.0, seconds=seconds, stiff=stiff, rub=0.85, thick=0.008, seed=seed), rest


# --- The rooms

COVERS = {("show", "living"): "stripes", ("show", "family"): "wine", ("party", "living"): "chevron", ("engineer", "living"): "band", ("den", "den"): "rib", ("icicles", "living"): ""}
"""What lies over the back of the sofa, by house and room. The granny squares are the ladder house's; empty: nothing."""


def cover(p: Mesh, room: str, x: float, wide: float, wool: Sequence[str]) -> None:
    kind = COVERS.get((p.__dict__.get("house", ""), room), "granny")
    dyes = {"stripes": ("#e0d6c0", "#a8505a", "#e0d6c0", "#6a8a9a"), "plaid": ("#6e1a1c", "#1e3a2c", "#c8b070"), "chevron": ("#5a2c18", "#c8702a", "#d8b060", "#e0d4b8"), "band": ("#4a5058", "#8a1c1c", "#c8c0ac"), "rib": ("#c8bca0", "#a89a7c"), "wine": ("#8a262a", "#5a161a")}
    if kind:
        afghan(p, x, wide, dyes.get(kind, wool), kind=kind)


def made_line(c: Room, x0: float, x1: float, z: float) -> None:
    """A string between two nails on the back wall with this month's drawings pegged to it."""
    p = c.p
    sag = lambda x: z - 0.09 * (1 - ((x - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)
    with c.on("back", 0):
        p.tube([(x, -0.02, sag(x)) for x in np.linspace(x0, x1, 9)], 0.0028, "cloth_plain", 3, srgb("#d8ccb0", "cloth_plain"), caps=False)
        for i, (name, w_, h_) in enumerate((("rocket_crayon", 0.2, 0.26), ("dinosaur_crayon", 0.27, 0.21), ("flowers_crayon", 0.2, 0.26), ("sleigh_crayon", 0.27, 0.21))):
            x = x0 + (x1 - x0) * (i + 0.55) / 4.1
            with at(p, (x, -0.024, sag(x) - h_ / 2 + 0.012), roll=(3, -2, 4, -3)[i]):
                hang(p, "prints", name, w_, h_, 0)
                for s in (-1, 1):
                    p.box((s * w_ * 0.36 - 0.006, -0.011, h_ / 2 - 0.035), (s * w_ * 0.36 + 0.006, -0.002, h_ / 2 + 0.018), "wood_raw", (0.72, 0.6, 0.42, 0), skip="kb")


def low_set(c: Room, on: str) -> None:
    """A set in a wooden case on a painted chest that came out of a nursery, the recorder on a pile of games beside it. Back at y 0."""
    p, a, rng = c.p, c.a, c.rng
    paint_ = srgb("#c8b078", "paint")
    drawers(p, 1.22, 0.6, "paint", paint_, 2, 0.48, 2)
    with at(p, (-0.16, -0.46, 0.6)):
        television(a, c.name, 0.78, on, wood=True, much=0.11, deep=0.42)
    with at(p, (0.42, -0.26, 0.6), -6):
        for i, name in enumerate(("game_castle", "game_harvest", "puzzle_box")):
            with at(p, (0, 0, 0.052 * i), (3, -7, 5)[i]):
                p.box((-0.15, -0.11, 0), (0.15, 0.11, 0.05), "paper", srgb(("#2e4632", "#8a2c20", "#34507a")[i], "paper"), skip="b")
                if i == 2:
                    with at(p, (0, 0, 0.0508), pitch=-90):
                        hang(p, "wares", name, 0.3, 0.22, 0)
    with at(p, (0.42, -0.25, 0.757), 8):
        recorder(p)
    top = 0.6 + 0.78 * 0.8
    with at(p, (-0.36, -0.24, top)):  # a snowman of cotton wool, a jar with a candle stub in it, and somebody's photograph
        for r, z in ((0.05, 0.045), (0.036, 0.115), (0.026, 0.165)):
            ball(p, (0, 0, z), r, "wool", (0.9, 0.88, 0.84, 0), 9, 5)
        p.lathe([(0.03, 0.18), (0.03, 0.184), (0.018, 0.185), (0.017, 0.215), (0.0005, 0.216)], "paper", 9, tint=srgb("#1c1c20", "paper"))
    with at(p, (0.02, -0.22, top), 8):
        stood(p, 0.22, 0.17, "family", rng, "oak", border=0.016)


def living(c: Room) -> None:
    layout = c("layout", "hearth")
    p, w, d, rng = c.p, c.w, c.d, c.rng
    c.dress("drapes", "#b8a888")
    cloth, style, kind = c("sofa", "floral"), c("sofa_style", "rolled"), c("tree", "natural")
    tv = c("tv", "tree") if c.lit("tv") else "off"
    wool = {"floral": ("#6a1a20", CREAM, "#8c2428", CREAM), "rose": ("#e0d8c8", "#7a94b0", "#c08a94", "#8aa08c")}.get(cloth, ("#2a2420", "#c89030", "#a83c24", "#3a6a4a", "#c8bca0", "#34507a"))
    flowers = 80 if cloth in ("floral", "rose", "sage") else 0

    own = layout == "hearth" and c("tale") == "handmade"  # the ranch house of the children: not its neighbour's room with a tent in it
    if own:
        c.o["wall"] = "green"
    if layout == "hearth":
        c.shell("cream", "beige", back=((0.35, 0.95, 1.2, 2.0),) if not own else ())
        if not own:
            with c.on("back", 0.775):
                window(p, 0.85, 0.95, 2.0)
                with at(p, (0, -0.08, 0)):
                    drape(p, -0.68, -0.3, 0.05, 2.2, "curtain", srgb("#b8a888", "curtain"), 4)
                    drape(p, 0.3, 0.68, 0.05, 2.2, "curtain", srgb("#b8a888", "curtain"), 4)
                    rod(p, -0.68, 0.68, 2.21, srgb("#4a3020", "metal"))
        tx, ty = w * 0.37, d - 1.0
        if kind in ("ceramic", "small"):
            with at(p, (tx, d - 0.45, 0)):
                put(p, borrow("table_round"), scale=(0.62, 0.62, 0.7))
                k = 16
                an = np.arange(k) / k * 6.283
                p.add(np.array([(0.47 * math.cos(t), 0.47 * math.sin(t), 0.5 + 0.035 * math.sin(4 * t)) for t in an] + [(0.4 * math.cos(t), 0.4 * math.sin(t), 0.712) for t in an] + [(0, 0, 0.714)]),
                      [*((i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)), *((k + i, k + (i + 1) % k, 2 * k) for i in range(k))], "cloth_plain", (0.95, 0.88, 0.76, 0), smooth=True)
            c.xmas(tx, d - 0.45, kind, z=0.715)
            with c.on("back", tx, 1.62):
                picture(p, 0.72, 0.55, "sea", rng)
            c.gifts([(tx - 0.42, d - 0.95, 2), (tx + 0.1, d - 1.02, 1)], 0.8)
        elif own:  # broad and not tall, and all that hangs in it was made at the kitchen table
            tx, ty = w * 0.52, d - 0.93
            c.xmas(tx, ty, kind, skirt="#d0b070", h=1.92, r=0.9, lean=3.2, balls=34, strands=0, tinsel=3, rope="paper", top="angel", dyes=("#a83a30", "#c89a3a", "#3a6a94", "#6a8a4a"))
            c.gifts([(tx - 0.72, ty - 0.55, 2), (tx - 0.98, ty - 0.12, 1), (tx - 0.42, ty - 0.78, 1), (tx + 0.8, ty - 0.35, 1), (tx + 1.02, ty + 0.12, 2)], 0.9, 0)
            made_line(c, w * 0.7, w - 0.1, 1.78)
            with c.on("left", d * 0.8, 1.5):
                framed(p, "prints", "stitch_house", 0.4, None, "oak", border=0.03)
        else:
            c.xmas(tx, ty, kind)
            c.gifts([(tx - 0.64, ty - 0.6, 2), (tx - 0.2, ty - 0.88, 1), (tx + 0.24, ty - 0.86, 2), (tx + 0.62, ty - 0.86, 1), (tx + 0.78, ty - 0.5, 2), (tx + 0.98, ty - 0.08, 1)], 1.0, 0)
            with c.on("left", d * 0.8, 1.5):
                picture(p, 0.62, 0.46, "landscape", rng)
        if w > 5.3:
            with c.on("back", w * 0.545, 1.56):
                picture(p, 0.7, 0.52, "snow", rng)
        with at(p, (w * 0.695, d - 0.06, 0) if not own else (1.0, d - 0.12, 0), -4 if not own else 13):
            if own:
                low_set(c, tv)
            else:
                tv_centre(c, 1.3, on=tv)
        with c.on("right", d - 1.42):
            fireplace(c, 1.4, fire=c("fire", "burning" if not own else "embers"), stockings=c("stockings", 3))
        with at(p, (0.52, 1.52, 0), 90):
            sofa(p, rng, cloth, 3, 2.0, style, flowers)
            if not own:  # theirs is the roof of a tent
                cover(p, c.name, -0.38, 0.72, wool)
            with at(p, (0.42, 0.02, 0.45), 14, pitch=-14):
                pillow(p, 0.42, "plaid", (0.55, 0.3, 0.32, 0))
        with at(p, (0.5, 2.86, 0)):
            table(p, 0.5, 0.5, 0.56, "oak", (0.42, 0.34, 0.28, 0), shelf=True)
            with at(p, (0, 0, 0.56)):
                lamp_table(c.a, c.name, "brass", 0.7, 0.5, c.lit("lamp"))
            with at(p, (0.15, -0.16, 0.56), 20):
                mug(p, srgb("#8c1a1c", "trim"))
        with at(p, (w * 0.5, 1.45, 0) if c("tale") != "handmade" else (1.42, 1.32, 0), 4 if c("tale") != "handmade" else 86):  # pushed aside where a tent has been put up
            table(p, 1.15, 0.58, 0.43, "walnut", (0.8, 0.72, 0.66, 0), legs="turned", over=0.05)
            if c.has("coffee"):
                coffee_things(c, 1.15, 0.43)
        with at(p, (w * 0.5 + 0.75, 1.95, 0) if c("tale") != "handmade" else (w * 0.44, 2.0, 0), 150):
            slippers(p, srgb("#5a7a94", "wool"))
        for i, (x, y) in enumerate(((w * 0.66, 2.2), (w * 0.62, 2.45))):  # somebody could not wait
            with at(p, (x, y, 0)):
                crumple(p, 0.085 - 0.02 * i, srgb("#a8262a", "paper"), c.seed + i)
        if c.has("cards"):
            with c.on("left", d * 0.44, 1.86):
                cards(c, 1.4, 9)
        for x, z, k, what in ((0.3, 1.42, 0.2, "family"), (0.355, 1.32, 0.16, "boy"), (0.41, 1.45, 0.22, "sisters")) if c.has("photos") else ():  # the wall of school photographs
            with c.on("left", d * x, z):
                picture(p, k, k * 1.25, what, rng, "walnut", border=0.018)
        if not own:
            with c.on("back", 0.775, 0, 0.05):  # and a string round the far window
                for i, (x, z) in enumerate([(-0.47, 0.98 + 0.21 * k) for k in range(5)] + [(-0.36 + 0.18 * k, 2.03) for k in range(5)] + [(0.47, 1.82 - 0.21 * k) for k in range(5)]):
                    c.a.bulb("c7", ("red", "green", "amber", "blue", "orange")[i % 5], (x, 0, z), (0, -0.8, -0.6), string=34)

    elif layout == "window":
        c.shell("rose", "rose")
        tx, ty = w * 0.74, 0.98
        c.xmas(tx, ty, kind, 0.98)
        if c("tale") == "trains":
            c.gifts([(tx - 0.5, ty - 0.3, 2), (tx - 0.56, ty + 0.14, 2), (tx - 0.3, ty + 0.44, 2), (tx + 0.12, ty + 0.5, 1)], 0.86, 2)
        else:
            c.gifts([(tx - 0.7, ty - 0.36, 3), (tx - 0.98, ty + 0.02, 2), (tx - 0.7, ty + 0.46, 2), (tx - 0.3, ty + 0.84, 1), (tx - 1.14, ty + 0.5, 1)], 1.0, 2)
        with at(p, (w * 0.42, d - 0.5, 0)):
            sofa(p, rng, cloth, 3, 2.1, style, flowers)
            cover(p, c.name, 0.52, 0.66, wool)
            with at(p, (-0.62, 0.0, 0.45), -12, pitch=-14):
                pillow(p, 0.42, "floral", (0.75, 0.55, 0.5, 0) if cloth != "brown" else (0.62, 0.52, 0.3, 0))
            with at(p, (-0.2, -0.05, 0.46), 12):  # a book left open on its face
                p.poly([(-0.11, -0.08, 0), (0, -0.08, 0.035), (0, 0.08, 0.035), (-0.11, 0.08, 0)], "paper", srgb("#2e4632", "paper"))
                p.poly([(0, -0.08, 0.035), (0.11, -0.08, 0), (0.11, 0.08, 0), (0, 0.08, 0.035)], "paper", srgb("#2e4632", "paper"))
        if c.has("art"):
            with c.on("back", w * 0.42, 1.62):
                picture(p, 1.0, 0.66, "snow", rng, "metal", srgb("#8a6a30", "metal"), 0.07)
        for s, x, base in ((-1, w * 0.42 - 1.35, "ginger"), (1, w * 0.42 + 1.35, "ginger")):
            if 0.3 < x < w - 0.3:
                with at(p, (x, d - 0.42, 0)):
                    put(p, borrow("plant_stand"), scale=(1.15, 1.15, 0.78))
                    with at(p, (0, 0, 0.595)):
                        lamp_table(c.a, c.name, base, 0.68, 0.36, c.lit("lamp" if s < 0 else "second"))
                    flex(p, [(0.0, 0.07, 0.602), (0.03 * s, 0.215, 0.6), (0.06 * s, 0.27, 0.36), (0.09 * s, 0.3, 0.1), (0.1 * s, 0.34, 0.16), (0.1 * s, 0.4, 0.3)])
        with at(p, (0.62, d * 0.38, 0), 68):
            armchair(c, (1.5, 0.95, 0.9), "#3c5a4a")
        with at(p, (0.42, d * 0.62, 0), 78):  # the small set on its stand
            table(p, 0.62, 0.42, 0.5, "oak", shelf=True)
            with at(p, (0, -0.16, 0.5)):
                television(c.a, c.name, 0.56, tv, much=0.08)
            with at(p, (0, -0.15, 0.17)):
                recorder(p, tv != "off")
        with at(p, (w * 0.4, d * 0.5, 0), -5):
            put(p, borrow("table_low"), scale=(0.68, 1.0, 0.76))
            if c.has("coffee"):
                coffee_things(c, 1.1, 0.42)
        with c.on("left", d * 0.62, 1.55):
            put(p, borrow("mirror"), (0, -0.02, -0.35))
        if c.has("cards"):
            with c.on("back", w * 0.42, min(c.h - 0.13, 2.28)):
                cards(c, 1.9, 11)
        for s, what in ((-1, "graduate"), (1, "sailor")) if c.has("art") else ():
            with c.on("back", w * 0.42 + s * 0.72, 1.6):
                picture(p, 0.24, 0.31, what, rng, "walnut", border=0.022)
        with c.on("right", d * 0.68):
            door(p, ajar=0, dark=False)
        with at(p, (w - 0.37, d - 0.42, 0), -50):
            put(p, borrow("clock_tall"))
            c.a.sound("clock", (0, 0, 1.6))
        with at(p, (w * 0.52, d * 0.44, 0), 30):
            crumple(p, 0.08, srgb("#1e4a30", "paper"), c.seed)

    else:  # chimney
        c.shell("sage", "green")
        with c.on("back", w * 0.52):
            fireplace(c, 1.7, "brick_old", c("fire", "burning"), c("stockings", 4), "landscape", 0.4)
        tx, ty = max(0.92, w * 0.17), d - 0.95
        c.xmas(tx, ty, kind, 0.98, "#1e4a30")
        c.gifts([(tx + 0.06, ty - 0.86, 2), (tx + 0.48, ty - 0.72, 1), (tx - 0.4, ty - 0.74, 2), (tx + 0.8, ty - 0.36, 2), (tx + 0.3, ty - 1.14, 1)], 1.0, 4)
        with at(p, (w - 0.52, d * 0.4, 0), -90):
            sofa(p, rng, cloth, 3, 2.0, style, flowers)
            cover(p, c.name, 0.3, 0.75, wool)
            with at(p, (-0.62, 0.0, 0.45), 10, pitch=-14):
                pillow(p, 0.4, "cloth_plain", srgb("#8c2428", "cloth_plain"))
        with at(p, (w - 0.36, d * 0.4 + 1.33, 0)):
            put(p, borrow("plant_stand"), scale=(1.15, 1.15, 0.75))
            with at(p, (0, 0, 0.57)):
                lamp_table(c.a, c.name, "green", 0.7, 0.42, c.lit("lamp"))
        with at(p, (0.55, d * 0.31, 0), 62):
            armchair(c, (0.7, 1.05, 0.75), "#8a4a28")
        with at(p, (0.36, 0.42 + 0.02, 0)):
            table(p, 0.42, 0.42, 0.55, "walnut")
            with at(p, (0, 0, 0.55)):
                lamp_table(c.a, c.name, "brass", 0.62, 0.3, c.lit("second"))
        with at(p, (w * 0.5, d * 0.42, 0), 3):
            table(p, 1.1, 0.6, 0.42, "oak", (0.42, 0.35, 0.3, 0), shelf=True)
            if c.has("coffee"):
                coffee_things(c, 1.1, 0.42)
        rug(p, w * 0.5, d * 0.44, 1.15, 0.85, (RED, CREAM, "#2e4632", "#8a7a5c", RED))
        with at(p, (w * 0.79, d - 0.32, 0), -14):
            table(p, 0.6, 0.42, 0.56, "oak", shelf=True)
            with at(p, (0, -0.15, 0.56)):
                television(c.a, c.name, 0.58, tv, much=0.08)
        if c.has("cards"):
            with c.on("left", d * 0.52, 1.7):
                cards(c, 1.5, 9)
        with c.on("right", d * 0.42, 1.62):
            picture(p, 0.9, 0.6, "landscape", rng)
        with at(p, (w * 0.36, d * 0.58, 0), 200):
            slippers(p, srgb("#7a2f34", "wool"))


def rug(p: Mesh, x: float, y: float, a: float, b: float, colours: tuple[str, ...]) -> None:
    """Braided, oval, sewn together out of old clothes: plait round plait, two fingers wide, the colours coming back in turn."""
    k = 36
    n = max(len(colours), round(b / 0.062))
    an = np.arange(k) / k * 2 * math.pi
    s = np.linspace(1, 0.5 / n, n + 1)
    v = [(x + a * e * math.cos(t), y + b * e * math.sin(t), (0.004, 0.012)[j > 0] + 0.0015 * (j % 2)) for j, e in enumerate(s) for t in an] + [(x, y, 0.012)]
    faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(n) for i in range(k)] + [(n * k + i, n * k + (i + 1) % k, (n + 1) * k) for i in range(k)]
    dyes = [srgb(c, "wool") for c in colours]
    patch(p, np.array(v), faces, "wool", [dim(dyes[(f // k * 2 + f // k // len(dyes)) % len(dyes)], 1.0 + 0.09 * (-1) ** (f % k + f // k)) for f in range(len(faces))])


def kitchen(c: Room) -> None:
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    mat, t = {"oak": ("oak", (0.46, 0.4, 0.34, 0)), "white": ("trim", (0.5, 0.49, 0.46, 0)), "dark": ("walnut", (0.8, 0.7, 0.6, 0))}[c("cabinets", "oak")]
    c.shell("white", "lino")
    c.dress("valance", "#d8d0bc")
    with c.on("left", d * 0.5):  # the pantry; an apron on its door, still floury
        door(p)
        apron(p)
    deep, cz, ux = 0.6, 0.9, 0.33
    fx = 0.82  # the fridge takes the left end
    sink = fx + (w - fx) * 0.42
    y = d - deep
    # Counter and what is under it
    quad(p, fx, 0.1, w, cz - 0.04, mat, dim(t, 0.8), y + 0.012)
    quad(p, fx, 0, w, 0.1, "paint", (0.08, 0.07, 0.06, 0), y + 0.07)
    n = max(3, round((w - fx) / 0.45))
    stove = n - 2
    for i in range(n):
        x0, x1 = fx + (w - fx) * i / n, fx + (w - fx) * (i + 1) / n
        if i == stove:
            pale = srgb("#cfc4a8", "enamel")
            p.bevel_box((x0 + 0.002, y - 0.024, 0.02), (x1 - 0.002, d - 0.03, cz + 0.004), 0.008, "enamel", pale)
            p.bevel_box((x0 + 0.015, y - 0.034, 0.17), (x1 - 0.015, y - 0.01, 0.76), 0.012, "enamel", pale)
            quad(p, x0 + 0.07, 0.3, x1 - 0.07, 0.62, "glass_dark", PLAIN, y - 0.0345)
            for zz in (0.3, 0.616):
                quad(p, x0 + 0.066, zz, x1 - 0.066, zz + 0.006, "chrome", PLAIN, y - 0.0352)
            p.tube([(x0 + 0.05, y - 0.034, 0.7), (x0 + 0.055, y - 0.07, 0.705), (x1 - 0.055, y - 0.07, 0.705), (x1 - 0.05, y - 0.034, 0.7)], 0.009, "chrome", 6)
            for k in range(4):
                ball(p, (x0 + (x1 - x0) * (0.2 + 0.2 * k), y - 0.03, 0.82), 0.017, "plastic", srgb("#1c1c20", "plastic"), 6, 2)
            for bx, by in ((0.28, 0.2), (0.72, 0.2), (0.28, 0.42), (0.72, 0.42)):
                p.lathe([(0.085, cz + 0.0045), (0.08, cz + 0.01), (0.052, cz + 0.01), (0.048, cz + 0.006), (0.0005, cz + 0.006)], "metal", 9, (x0 + (x1 - x0) * bx, y + by, 0), (0.12, 0.12, 0.125, 0))
            with at(p, (x0 + (x1 - x0) * 0.7, y + 0.2, cz + 0.01), 30):
                p.lathe(rounded([(0.08, 0), (0.095, 0.03), (0.085, 0.1), (0.04, 0.138), (0.012, 0.15), (0.001, 0.176)], 2), "enamel", 18, tint=srgb("#a8262a", "enamel"))
                p.tube([(-0.07, 0, 0.1), (-0.05, 0, 0.2), (0.05, 0, 0.2), (0.07, 0, 0.1)], 0.008, "plastic", 4, srgb("#141416", "plastic"), caps=False)
                p.tube([(0.08, 0, 0.05), (0.14, 0, 0.12)], [0.018, 0.009], "enamel", 6, srgb("#a8262a", "enamel"), caps=False)
        else:
            panel(p, x0 + 0.015, 0.7, x1 - 0.015, 0.84, mat, t, y=y + 0.012)
            panel(p, x0 + 0.015, 0.13, x1 - 0.015, 0.68, mat, t, True, 1 if i % 2 else -1, y + 0.012)
    lam: Tint = (0.5, 0.45, 0.38, 0)
    edge = [(y - 0.024, cz - 0.04), (y - 0.03, cz - 0.034), (y - 0.03, cz - 0.01), (y - 0.026, cz - 0.003), (y - 0.017, cz)]  # one sheet, rolled over the front
    m_ = len(edge)
    basin(p, fx, y - 0.017, w, d, cz, (sink - 0.33, d - 0.5, sink + 0.33, d - 0.18), lam)
    p.add(np.array([(q, *e) for q in (fx, w) for e in edge]), [(i, m_ + i, m_ + i + 1, i + 1) for i in range(m_ - 1)], "linoleum", lam, smooth=True)
    p.poly([(fx, y - 0.03, cz - 0.04), (fx, y - 0.03, cz), (fx, d, cz), (fx, d, cz - 0.04)], "linoleum", lam)
    p.box((fx, d - 0.02, cz), (w, d, cz + 0.1), "linoleum", (0.5, 0.45, 0.38, 0), skip="bkr")
    # Window over the sink, lace over that
    with c.on("back", sink):
        window(p, 0.95, 1.08, 1.92, bars=(2, 2))
        with at(p, (0, -0.07, 0)):
            drape(p, -0.56, 0.56, 1.66, 2.02, "curtain", (0.5, 0.48, 0.44, 0), 9, 0.018, hem=srgb("#a83a34", "curtain"), rows=3)
        for i in range(5):  # candle bridge on the sill
            with at(p, (-0.24 + 0.12 * i, -0.06, 1.06 + 0.05 * (1.6 - abs(i - 2) * 0.6))):
                p.lathe([(0.007, -0.05), (0.007, 0.05)], "trim", 5)
                c.a.bulb("c7", "orange", (0, 0, 0.05), (0, 0, 1), string=31)
        with at(p, (0, -0.135, cz + 0.006)):
            taps(p)
    # Cupboards on the wall
    soffit = 2.12
    p.box((fx, d - ux - 0.02, soffit), (w, d, h), "plaster", (0.46, 0.45, 0.42, 0), skip="tkr")
    for a0, a1 in ((fx, sink - 0.56), (sink + 0.56, w)):
        if a1 - a0 < 0.25:
            continue
        p.box((a0, d - ux, 1.42), (a1, d, soffit), mat, dim(t, 0.85), skip="tk")
        m = max(1, round((a1 - a0) / 0.42))
        for i in range(m):
            panel(p, a0 + (a1 - a0) * i / m + 0.008, 1.435, a0 + (a1 - a0) * (i + 1) / m - 0.008, soffit - 0.012, mat, t, True, 1 if i % 2 == 0 else -1, d - ux)
    if c.lit("stove"):
        sx = fx + (w - fx) * (stove + 0.5) / n
        quad(p, sx - 0.17, 1.385, sx + 0.17, 1.42, "lit", glow("#ffd8a0", 2.0), d - ux + 0.02)
        c.a.lamp("ceiling", (sx, d - 0.26, 1.36), 0.13, (1, 0.5, 0.17), 0.05, c.name)
    # The fridge, and the gallery on it
    white = srgb("#d8d2c0", "enamel")
    p.bevel_box((0.065, d - 0.7, 0.02), (fx - 0.035, d - 0.04, 1.69), 0.02, "enamel", white)
    for z0, z1 in ((0.07, 1.168), (1.18, 1.7)):  # two doors, padded round their edges
        p.bevel_box((0.06, d - 0.7625, z0), (fx - 0.03, d - 0.69, z1), 0.018, "enamel", white)
    fy = d - 0.763
    for z0, z1 in ((0.7, 1.12), (1.23, 1.5)):
        p.tube([(fx - 0.095, fy, z0), (fx - 0.095, fy - 0.034, z0 + 0.025), (fx - 0.095, fy - 0.038, (z0 + z1) / 2), (fx - 0.095, fy - 0.034, z1 - 0.025), (fx - 0.095, fy, z1)], 0.0095, "chrome", 6)
    art(p, 0.24, 0.98, 0.2, 0.15, fy - 0.002, 0, rng)
    art(p, 0.5, 0.94, 0.17, 0.22, fy - 0.002, 1, rng)
    art(p, 0.3, 0.72, 0.21, 0.16, fy - 0.002, 2, rng)
    art(p, 0.27, 1.42, 0.16, 0.2, fy - 0.002, 3, rng)
    for i in range(7):
        with at(p, (0.13 + 0.075 * i, fy - 0.004, 1.63 + 0.012 * math.sin(i * 2)), roll=float(rng.uniform(-25, 25))):
            quad(p, -0.014, -0.02, 0.014, 0.02, "plastic", srgb(("#c02020", "#2050a0", "#20803a", "#c8a020")[i % 4], "plastic"))
    p.box((0.1, d - 0.6, 1.71), (0.45, d - 0.2, 1.83), "paint", srgb("#a88a50"))  # tins on top, for the biscuits
    p.lathe([(0.12, 1.71), (0.12, 1.86), (0.125, 1.86), (0.125, 1.89), (0.001, 1.895)], "paint", 12, (0.6, d - 0.45, 0), srgb("#8c1a1c"))
    # On the counter
    for i, (x, r, tall) in enumerate(((sink + 0.49, 0.075, 0.2), (sink + 0.65, 0.065, 0.17), (sink + 0.79, 0.055, 0.14)) if c("tale") != "dishes" else ()):
        p.lathe([(r * 0.95, 0), (r, 0.012), (r, tall), (r * 1.03, tall + 0.004), (r * 1.0, tall + 0.026), (0.012, tall + 0.042), (0.019, tall + 0.056), (0.0005, tall + 0.068)], "glaze", 18, (x, d - 0.2, cz), srgb("#c9b48c", "glaze"))
        disc_front(p, x, d - 0.2 - r - 0.002, cz + tall * 0.5, r * 0.5, srgb("#8c2a24"), 14)
    with at(p, (fx + 0.24, d - 0.3, cz), 12):  # coffee machine, its light still on
        p.bevel_box((-0.09, -0.12, 0), (0.09, 0.1, 0.04), 0.01, "plastic", srgb("#1c1c20", "plastic"))
        p.box((-0.086, 0.02, 0.035), (0.086, 0.1, 0.3), "plastic", srgb("#1c1c20", "plastic"), skip="bt")
        p.bevel_box((-0.09, -0.12, 0.25), (0.09, 0.1, 0.33), 0.014, "plastic", srgb("#1c1c20", "plastic"))
        p.lathe([(0.055, 0.045), (0.07, 0.1), (0.05, 0.17), (0.052, 0.19)], "glass_dark", 9, (0, -0.04, 0), (0.9, 0.5, 0.3, 0))
        quad(p, 0.05, 0.015, 0.065, 0.025, "lit", glow("#ff2a10", 2.5), -0.122)
    # The table by the window, under its lamp
    tx, ty, tz = w * 0.55, 1.12, 0.74
    with at(p, (tx, ty, 0)):
        p.lathe([(0.545, tz - 0.035), (0.562, tz - 0.026), (0.565, tz - 0.012), (0.55, tz)], "oak", 28, tint=t if mat == "oak" else PLAIN)
        disc(p, (0, 0, tz), 0.55, "oak", t if mat == "oak" else PLAIN, 28)
        p.lathe(rounded([(0.24, 0), (0.2, 0.05), (0.06, 0.13), (0.052, 0.25), (0.075, 0.4), (0.055, 0.55), (0.12, tz - 0.035)], 1), "oak", 9, tint=t if mat == "oak" else PLAIN)
    for ang, off, turn in ((152, 0.74, 0), (28, 0.72, 10), (84, 0.72, 8)):
        q = math.radians(ang)
        with at(p, (tx + off * math.cos(q), ty + off * math.sin(q), 0), ang - 90 + turn):
            chair(p, "windsor", "oak", (0.42, 0.34, 0.27, 0))
    with at(p, (tx, ty, tz)):
        if c("story", "baking") == "baking":
            with at(p, (-0.02, 0.05, 0), 22):
                gingerbread(p, rng)
            with at(p, (-0.36, 0.12, 0)):
                p.lathe([(0.05, 0), (0.1, 0.04), (0.125, 0.09), (0.118, 0.09), (0.06, 0.03)], "plastic", 14, tint=srgb("#2f6a4a", "plastic"))
                disc(p, (0, 0, 0.06), 0.1, "trim", (0.62, 0.58, 0.5, 0), 12)
                p.tube([(0.02, 0, 0.06), (0.14, 0.02, 0.17)], 0.008, "oak", 4)
            with at(p, (0.36, 0.1, 0) if c("tale") != "dishes" else (-0.12, 0.36, 0)):  # jar of sweets
                for i in range(26):
                    q, z = i * 2.4, 0.012 + 0.0052 * i
                    ball(p, (0.036 * math.cos(q), 0.036 * math.sin(q), z), 0.013, "plastic", srgb(("#c02020", "#20803a", "#c8a020", "#d8d0c0", "#2050a0")[i % 5], "plastic"), 4, 2)
                p.lathe([(0.052, 0.155), (0.052, 0.18), (0.001, 0.185)], "paint", 10, tint=srgb("#a8262a"))
            for i in range(7):  # on a sheet: iced, half iced, not yet
                x, y0 = -0.16 + 0.09 * (i % 4), -0.33 + 0.085 * (i // 4)
                with at(p, (x, y0, 0.012), pitch=-90, yaw=15 * i):
                    if i % 2:
                        star(p, 0.036, "paint", srgb("#c9b48c") if i > 2 else srgb("#8a4c22"), 0.004)
                    else:
                        slab(p, [(-0.012, -0.03), (0.012, -0.03), (0.012, -0.018), (0.034, -0.018), (0, 0.04), (-0.034, -0.018), (-0.012, -0.018)], 0.005, "paint", srgb("#2f6a3a") if i < 4 else srgb("#8a4c22"))
            level(p, -0.24, -0.4, 0.24, -0.2, 0.004, "metal", (0.4, 0.4, 0.42, 0))
            for i in range(9):  # flour
                x, y0, s = rng.uniform(-0.42, 0.4), rng.uniform(-0.4, 0.2), rng.uniform(0.012, 0.035)
                clutter.spilt(p, (x, y0, 0.0015), s, (0.6, 0.58, 0.54, 0), i)
        else:
            with at(p, (0.05, -0.15, 0), -12):  # the letter, with the pencil on it, and cocoa gone cold
                level(p, -0.1, -0.14, 0.1, 0.14, 0.002, "paper", (1, 0.97, 0.88, 0))
                for i in range(7):
                    level(p, -0.075, 0.1 - 0.03 * i, 0.075 - 0.03 * ((i * 5) % 3), 0.107 - 0.03 * i, 0.003, "paper", srgb("#b02020" if i == 0 else "#28407a", "paper"))
                p.tube([(0.03, -0.1, 0.007), (0.13, 0.0, 0.007)], 0.004, "paint", 5, srgb("#c89020"))
            with at(p, (0.26, -0.02, 0), 40):
                mug(p, srgb("#1e4a30", "trim"))
            with at(p, (-0.24, -0.06, 0)):
                cookies(p, rng)
            with at(p, (0, 0.22, 0)):
                vase_plant(p, rng, "poinsettia", srgb("#a8843c", "plastic"))
            for i in range(6):
                with at(p, (-0.2 + 0.045 * i, -0.3 + 0.03 * math.sin(i * 2.2), 0.004), 40 * i):
                    p.box((-0.035, -0.004, 0), (0.035, 0.004, 0.008), "plastic", srgb(("#c02020", "#2050a0", "#20803a", "#c8a020", "#8a3a8a", "#d06020")[i], "plastic"), skip="b")
    if c("story", "baking") == "baking" and c("tale") != "dishes":
        with at(p, (w - 0.2, d - 0.22, cz)):
            vase_plant(p, rng, "poinsettia", srgb("#a8843c", "plastic"), 0.95)
    hang = 1.62
    with at(p, (tx, ty + 0.05, 0)):
        p.tube([(0, 0, h), (0.012, 0, (h + hang) / 2 + 0.1), (0, 0, hang + 0.2)], 0.007, "chrome", 4, srgb("#a87c34", "chrome"), caps=False)
        on = c.lit("lamp")
        k = 24
        prof = [(0.05, 0.2), (0.12, 0.17), (0.19, 0.09), (0.215, 0.0)] if c("lamp", "glass") == "glass" else [(0.03, 0.18), (0.07, 0.13), (0.17, 0.02), (0.175, 0.0)]
        an = np.arange(k) / k * 6.283
        v = np.array([(r * math.cos(q), r * math.sin(q), hang + z) for r, z in prof[::-1] for q in an])
        faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(3) for i in range(k)]
        if c("lamp", "glass") == "glass":  # leaded panes: cream above, flowers in the rim
            tone = [glow(("#c02414", "#ffb45c", "#1f7a30", "#ffb45c")[(f % k) % 4] if f < k else "#ff9c40", (0.35, 0.6, 0.35)[f // k]) for f in range(len(faces))]
            patch(p, v, faces, "lit" if on else "curtain", tone)
            patch(p, v * (0.985, 0.985, 1), [q[::-1] for q in faces], "lit" if on else "curtain", tone)
            for q in an[::2]:
                p.poly([(r * 1.012 * math.cos(q + s), r * 1.012 * math.sin(q + s), hang + z) for s, (r, z) in [(-0.022, prof[3]), (0.022, prof[3]), (0.022, prof[2]), (-0.022, prof[2])]], "metal", (0.12, 0.1, 0.08, 0))
        else:
            patch(p, v, faces, "paint", [srgb("#8c1a1c")] * len(faces))
            patch(p, v * (0.985, 0.985, 1), [q[::-1] for q in faces], "trim", [WHITE] * len(faces))
        if on:
            light_bulb(p, (0, 0, hang + 0.035), 6, 0.032)
            c.a.lamp("ceiling", (0, 0, hang + 0.01), 0.55, room=c.name, size=0.035)
    # The stool someone small stood on, the cat's two bowls
    with at(p, (tx - 0.86, ty + 0.98, 0), 18):
        table(p, 0.4, 0.26, 0.24, "paint", srgb("#2f5a80"), over=0.02)
    for i, x in enumerate((w - 0.32, w - 0.56)):
        p.lathe([(0.08, 0), (0.07, 0.035), (0.06, 0.035), (0.05, 0.012)], "plastic", 10, (x, d - 1.02 - 0.05 * i, 0), srgb("#a8262a" if i else "#2f5a80", "plastic"))
        disc(p, (x, d - 1.02 - 0.05 * i, 0.024), 0.058, "paint", srgb("#4a2a18") if i else srgb("#6a7a80"), 8)
    # Washing up left to drip beside the sink
    with at(p, (sink - 0.6, d - 0.28, cz)):
        rack(p)
    paper_chain(c, fx + 0.1, w - 0.1, d - ux - 0.06, 2.3)
    # The right wall: telephone with a cord that has been stretched to every corner of the house, a calendar
    with c.on("right", d * 0.5, 1.42):
        p.bevel_box((-0.05, -0.06, -0.11), (0.05, 0, 0.11), 0.012, "plastic", srgb("#b8a478", "plastic"))
        p.tube([(-0.03, -0.075, -0.1), (-0.035, -0.095, 0), (-0.03, -0.075, 0.1)], [0.022, 0.014, 0.022], "plastic", 6, srgb("#b8a478", "plastic"))
        s = np.linspace(0, 1, 60)
        x = -0.03 + 0.26 * np.sin(s * math.pi) * s
        p.tube(np.c_[x + 0.009 * np.cos(s * 150), -0.03 + 0.009 * np.sin(s * 150), -0.11 - 0.62 * np.sin(s * math.pi) ** 0.8 + 0.05 * s], 0.003, "plastic", 3, srgb("#b8a478", "plastic"), caps=False)
    with c.on("right", d * 0.33, 1.5):
        with at(p, (0, -0.004, 0.12)):
            paint(p, 0.14, 0.11, "snow", rng)
        quad(p, -0.14, -0.24, 0.14, 0.0, "paper", (1, 0.97, 0.9, 0), -0.003)
        for i in range(24):  # crossed off, but for one
            x, z = -0.115 + 0.038 * (i % 7), -0.04 - 0.045 * (i // 7)
            quad(p, x - 0.012, z - 0.013, x + 0.012, z + 0.013, "paper", srgb("#a02020" if i < 23 else "#c8c0b0", "paper"), -0.004)
    c.a.sound("music", (w - 0.5, d - 0.3, 1.1))
    c.a.sound("hum", (0.4, d - 0.4, 0.3))


def basin(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, hole: tuple[float, float, float, float], top: Tint, deep: float = 0.17) -> None:
    """A counter's top from x0, y0 to x1, y1 at height z with a steel basin let into it: a rim that lies on it, walls, a floor with its drain."""
    a, b, c, e = hole
    for q in ((x0, y0, a, y1), (c, y0, x1, y1), (a, y0, c, b), (a, e, c, y1)):
        level(p, *q, z, "linoleum", top)
    steel = (0.44, 0.44, 0.45, 0)
    k = 6

    def ring(g: float, r: float, h: float) -> np.ndarray:  # a rectangle drawn in by g, corners of radius r
        out = []
        for cx, cy, turn in ((c - g - r, e - g - r, 0), (a + g + r, e - g - r, 1), (a + g + r, b + g + r, 2), (c - g - r, b + g + r, 3)):
            for q in np.linspace(0, math.pi / 2, k) + turn * math.pi / 2:
                out.append((cx + r * math.cos(q), cy + r * math.sin(q), h))
        return np.array(out)

    rows = [ring(-0.022, 0.035, z + 0.0005), ring(-0.02, 0.035, z + 0.006), ring(-0.004, 0.04, z + 0.007), ring(0.006, 0.045, z - 0.004), ring(0.016, 0.05, z - deep + 0.03), ring(0.045, 0.05, z - deep)]
    n = len(rows[0])
    tone = np.repeat((0.9, 1.1, 1.1, 0.8, 0.55, 0.6), n)
    p.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(5) for i in range(n)], "chrome", np.c_[np.outer(tone, steel[:3]), np.zeros(6 * n)], smooth=True)
    p.poly(rows[-1], "chrome", dim(steel, 0.6))
    p.lathe([(0.04, z - deep + 0.0015), (0.032, z - deep + 0.002), (0.012, z - deep - 0.004), (0.0005, z - deep - 0.004)], "chrome", 12, ((a + c) / 2, (b + e) / 2, 0), (0.3, 0.3, 0.31, 0))


def taps(p: Mesh) -> None:
    """On a steel bridge: a spout that reaches over the basin (toward -y), a cross handle on either side."""
    p.bevel_box((-0.13, -0.024, 0), (0.13, 0.024, 0.014), 0.006, "chrome")
    q = np.linspace(0, 1, 11)
    p.tube([(0, 0, 0.01), (0, 0, 0.1), *[(0, -0.075 * (1 - math.cos(e)), 0.16 + 0.07 * math.sin(e)) for e in q * math.pi * 0.93], (0, -0.152, 0.13)], [0.015, 0.012, *[0.0105] * 11, 0.0115], "chrome", 10)
    for s in (-1, 1):
        p.lathe([(0.019, 0.012), (0.015, 0.02), (0.012, 0.045), (0.015, 0.05), (0.0005, 0.056)], "chrome", 10, (s * 0.1, 0, 0))
        for turn in (0.4 * s, 0.4 * s + math.pi / 2):
            p.tube([(s * 0.1 - 0.027 * math.cos(turn), -0.027 * math.sin(turn), 0.048), (s * 0.1 + 0.027 * math.cos(turn), 0.027 * math.sin(turn), 0.048)], 0.006, "chrome", 6)


def disc_front(p: Mesh, x: float, y: float, z: float, r: float, tint: Tint, sides: int = 8, mat: str = "paint") -> None:
    p.poly([(x + r * math.cos(t), y, z + r * math.sin(t)) for t in np.arange(sides) / sides * 6.283], mat, tint)


def art(p: Mesh, x: float, z: float, w: float, h: float, y: float, kind: int, rng: np.random.Generator) -> None:
    """A child's drawing held by a magnet. kind: as pictures.drawing takes it."""
    with at(p, (x, y, z), roll=float(rng.uniform(-5, 5))):
        drawing(p, w / 2, h / 2, kind, rng)
        ball(p, (0, -0.009, h * 0.44), 0.009, "plastic", srgb("#c02020", "plastic"), 5, 2)


def apron(p: Mesh, dye: str = "#8c1a1c") -> None:
    """Hung by its neck on a hook on a door (as `door` makes it), its strings trailing, still floury where hands were wiped."""
    with at(p, (0.02, -0.03, 1.7)):
        p.tube([(0, 0.02, 0.012), (0, -0.012, 0.0), (0, -0.03, 0.004), (0, -0.036, 0.022)], 0.004, "chrome", 5, srgb("#a87c34", "chrome"))
        nu, nv = 12, 14
        u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1))
        wide = np.interp(v, [0, 0.62, 0.7, 1.0], [0.36, 0.36, 0.17, 0.125])
        x, z = u * wide, -0.98 + 0.86 * v
        gather = np.interp(v, [0, 0.5, 1.0], [0.72, 0.6, 0.55])
        q = np.stack([x * gather, -0.034 - 0.018 * np.sin(u * 8 + v * 2) * (1.05 - v) - 0.01 * np.cos(u * 3), z], -1)
        y = fall(q, np.stack([x, z], -1), (v > 0.999) & (np.abs(np.abs(u) - 1) < 0.01) | (v > 0.999) & (np.abs(u) < 0.01), wall=0.0, seconds=1.3, stiff=0.12, seed=6)
        y[..., 1] = np.minimum(y[..., 1], -0.008)
        t = srgb(dye, "cloth_plain")
        ridge = y[..., 1] - y[..., 1].mean(1, keepdims=True)
        tone = np.clip(1.0 - ridge * 9, 0.6, 1.3)
        flour = 0.75 * np.exp(-((u - 0.4) ** 2) / 0.05 - ((v - 0.44) ** 2) / 0.012) + 0.6 * np.exp(-((u + 0.35) ** 2) / 0.05 - ((v - 0.4) ** 2) / 0.01)
        ink = np.outer(tone.ravel(), t[:3]) + flour.ravel()[:, None] * (np.array((0.6, 0.57, 0.52)) - np.array(t[:3]))
        sheets(p, y, np.stack([x, z], -1), "cloth_plain", np.c_[np.clip(ink, 0, 1), np.zeros(ink.shape[0])], True)
        for s, i in ((-1, 0), (1, nu)):
            a = y[-1, i]
            p.tube([a + (0, -0.002, -0.004), a * (0.6, 1, 1) + (0, 0.004, 0.07), (s * 0.004, -0.034, 0.008)], 0.005, "cloth_plain", 4, t, caps=False)
            b = y[round(nv * 0.64), i]
            p.tube([b, b + (s * 0.012, 0.0, -0.09), b + (s * 0.004, 0.004, -0.24), b + (s * 0.018, 0.002, -0.4 - 0.05 * s)], 0.0045, "cloth_plain", 4, dim(t, 0.9), caps=False)
        k = y[4:8, 3:8] + (0, -0.006, 0)  # its pocket, a little open at the top
        k[-1, 1:-1, 1] -= 0.008
        sheets(p, k, np.stack([x, z], -1)[4:8, 3:8], "cloth_plain", dim(t, 0.84), True)


def paper_chain(c: Room, x0: float, x1: float, y: float, z: float, links: int = 26) -> None:
    """Made at the kitchen table, hung a little lower on one side: loops of paper through each other, one seen round, the next from its edge."""
    n = 9
    q = np.arange(n) / n * 2 * math.pi
    for i in range(links):
        x = x0 + (x1 - x0) * (i + 0.5) / links
        t = srgb(("#a01c20", "#1f6a38", "#c8b48c")[i % 3], "paper")
        with at(c.p, (x, y, z - 0.12 * abs(math.sin((i + 0.5) / links * 3 * math.pi)) - 0.05 * i / links), roll=14 * math.cos(i / links * 9)):
            rr = (x1 - x0) / links * 0.72
            if i % 2:  # the strip itself, bent toward the eye
                a = np.linspace(-1, 1, 5)
                v = np.vstack([np.c_[rr * 1.02 * np.sin(a * 1.45), -0.01 - 0.024 * np.cos(a * 1.45), np.full(5, s * 0.011)] for s in (-1, 1)])
                c.p.add(v, [(k, k + 1, 6 + k, 5 + k) for k in range(4)], "paper", np.c_[np.outer(np.tile([0.6, 0.95, 1.15, 0.95, 0.6], 2), t[:3]).clip(0, 1), np.zeros(10)], smooth=True)
            else:
                v = np.vstack([np.c_[rr * k * np.cos(q), np.full(n, e), rr * k * np.sin(q)] for k, e in ((0.86, -0.016), (1.0, 0.004))])
                c.p.add(v, [(k, (k + 1) % n, n + (k + 1) % n, n + k)[::-1] for k in range(n)], "paper", np.c_[np.outer(np.r_[np.full(n, 1.1), np.full(n, 0.7)], t[:3]).clip(0, 1), np.zeros(2 * n)], smooth=True)


def rack(p: Mesh) -> None:
    """A tray with a wire rack in it: plates on edge, a mug upside down, spoons in a pot."""
    wire = srgb("#d8ccb0", "plastic")
    p.bevel_box((-0.19, -0.14, 0.0), (0.19, 0.14, 0.012), 0.005, "plastic", dim(wire, 0.9))
    for z, g in ((0.05, 0.0), (0.095, 0.004)):
        p.tube([(-0.18 - g, -0.13, z), (0.18 + g, -0.13, z), (0.18 + g, 0.13, z), (-0.18 - g, 0.13, z), (-0.18 - g, -0.13, z)], 0.0032, "plastic", 5, wire, caps=False)
    for x, yy in ((-0.18, -0.13), (0.18, -0.13), (0.18, 0.13), (-0.18, 0.13)):
        p.tube([(x, yy, 0.01), (x, yy, 0.096)], 0.0032, "plastic", 5, wire, caps=False)
    for i in range(9):
        x = -0.165 + 0.027 * i
        for s in (-1, 1):
            p.tube([(x, s * 0.05, 0.012), (x, s * 0.058, 0.085)], 0.0022, "plastic", 3, wire, caps=False)
    for i in range(5):
        r = 0.112 - 0.018 * (i in (1, 4))
        with at(p, (-0.147 + 0.054 * i, 0, 0.016 + r), 90, pitch=80 + 2 * math.sin(i * 2)):
            plate(p, r, (0.6, 0.59, 0.56, 0), (srgb("#3f5f86", "trim") if i % 2 else None), 16)
    with at(p, (0.135, -0.08, 0.104), pitch=180):
        mug(p, srgb("#5a7a94", "trim"))
    with at(p, (0.14, 0.07, 0.012)):
        p.lathe([(0.034, 0), (0.036, 0.1), (0.033, 0.1), (0.031, 0.01)], "plastic", 14, tint=wire)
        for i in range(5):
            q = i * 1.26
            p.tube([(0.01 * math.cos(q), 0.01 * math.sin(q), 0.02), (0.03 * math.cos(q), 0.03 * math.sin(q), 0.145 + 0.012 * (i % 3))], 0.0024, "chrome", 4)
            ball(p, (0.033 * math.cos(q), 0.033 * math.sin(q), 0.158 + 0.012 * (i % 3)), 0.011, "chrome", PLAIN, 7, 4, 1.5)


def gingerbread(p: Mesh, rng: np.random.Generator) -> None:
    """A house of gingerbread: icing on the eaves, sweets on the roof, one wall a little out of true."""
    w, d, h, r = 0.13, 0.1, 0.12, 0.13
    brown, ice = srgb("#8a4c22"), (0.68, 0.67, 0.64, 0)
    k = 14
    p.poly([(0.24 * math.cos(t), 0.2 * math.sin(t), 0.003) for t in np.arange(k) / k * 6.283], "trim", ice)
    p.box((-w, -d, 0), (w, d, h), "paint", brown, skip="bt")
    for s in (-1, 1):
        p.poly([(-w, s * d, h), (w, s * d, h), (0, s * d, h + r)][:: -s], "paint", brown)
        roof = lambda u, v, s=s: np.c_[s * (w + 0.03) * (1 - v), (u - 0.5) * 2 * (d + 0.02) * s, h - 0.025 + (r + 0.035) * v]
        cells(p, roof, 1, 1, "trim", lambda i, j: ice, False)
        for i in range(4):
            for j in range(3):
                q = roof(np.array([(i + 0.5) / 4]), np.array([(j + 0.4) / 3.2]))[0]
                ball(p, q + (s * 0.004, 0, 0.004), 0.011, "plastic", srgb(("#c02020", "#20803a", "#c8a020", "#d06020", "#8a3a8a")[(i + j * 2) % 5], "plastic"), 5, 3)
        n = 7
        for i in range(n):  # icicles of icing
            y = -d - 0.02 + (2 * d + 0.04) * (i + 0.5) / n
            p.poly([(s * (w + 0.031), y - 0.014, h - 0.022), (s * (w + 0.031), y + 0.014, h - 0.022), (s * (w + 0.031), y, h - 0.03 - float(rng.uniform(0.012, 0.035)))][::s][::-1], "trim", ice)
    p.tube([(-w - 0.03, -d - 0.022, h - 0.02), (0, -d - 0.022, h + r + 0.012), (w + 0.03, -d - 0.022, h - 0.02)], 0.008, "trim", 5, ice)
    quad(p, -0.028, 0, 0.028, 0.075, "paint", srgb("#c8a020"), -d - 0.001)
    for s in (-1, 1):
        quad(p, s * 0.08 - 0.022, 0.04, s * 0.08 + 0.022, 0.085, "trim", ice, -d - 0.001)
        quad(p, s * 0.08 - 0.015, 0.047, s * 0.08 + 0.015, 0.078, "paint", srgb("#c8902a"), -d - 0.002)
        p.tube([(s * 0.05, -d - 0.05, 0), (s * 0.05, -d - 0.05, 0.05), (s * 0.03, -d - 0.05, 0.062)], 0.005, "plastic", 4, srgb("#c02020", "plastic"), caps=False)
    disc_front(p, 0, -d - 0.002, h + 0.05, 0.022, ice, 8, "trim")
    p.box((0.05, -0.02, h + 0.05), (0.085, 0.02, h + r + 0.02), "paint", brown, skip="b")


def dining(c: Room) -> None:
    p, w, d, rng = c.p, c.w, c.d, c.rng
    c.shell("damask", "rose")
    c.dress("tied", "#c8bca4")
    dark: Tint = (0.62, 0.5, 0.42, 0)
    tx, y0, y1, half, tz = w * 0.5, 0.85, min(d - 1.05, 3.3), 0.53, 0.75
    # The cloth, falling in soft folds at its corners
    hue = {"white": (0.6, 0.595, 0.585, 0), "red": srgb("#7a1c20", "cloth_plain"), "green": srgb("#1f4a34", "cloth_plain")}[c("cloth", "white")]
    white = c("cloth", "white") == "white"
    cm = "trim" if white else "cloth_plain"
    p.push((tx, 0, 0))
    k = 9
    cloth_ = tablecloth(p, -half, y0, half, y1, tz, 0.27, "plaster" if white else cm, hue, c.seed)  # damask, and as matt
    for s in (-1, 1):
        for yy in (y0 + 0.15, y1 - 0.15):
            p.lathe([(0.018, 0), (0.028, 0.05), (0.022, 0.1), (0.038, 0.28), (0.026, 0.4), (0.042, 0.47), (0.042, 0.56)], "walnut", 7, (s * (half - 0.1), yy, 0), dark)
    # The runner, over both ends: it falls as the cloth under it falls, to a point with a tassel
    wine, gold = srgb("#7a1c20" if white else "#c8b890", "cloth_plain"), srgb("#a8843c" if white else "#7a1c20", "cloth_plain")
    across, falls = np.array([-0.16, -0.148, -0.136, -0.07, 0.0, 0.07, 0.136, 0.148, 0.16]), np.array([0.0, 0.2, 0.5, 0.82, 0.89, 1.0])
    n, rows_ = len(across), []
    for s, y_ in ((-1, y0), (1, y1)):
        end = []
        for q in falls:
            deep = 0.15 + 0.1 * (1 - np.abs(across) / 0.16)
            zz, yy = tz + 0.002 - q * deep, np.empty(n)
            for i, x_ in enumerate(across):
                near = np.hypot((cloth_[..., 0] - x_) / 0.1, (cloth_[..., 2] - zz[i]) / 0.07) < 1
                out_ = s * (cloth_[..., 1] - y_)
                out_ = out_[near & (out_ > -0.03)]
                yy[i] = max(float(out_.max()) if len(out_) else 0.0, 0.004 + 0.02 * math.sqrt(q)) + 0.006
            yy = (np.r_[yy[:1], yy[:-1]] + 2 * yy + np.r_[yy[1:], yy[-1:]]) / 4 + 0.004
            end.append(np.c_[across, y_ + s * yy, zz + (0.0025 if q == 0 else 0)])
        rows_ += [*end[::-1], np.c_[across, np.full(n, y_ - s * 0.04), np.full(n, tz + 0.0045)]] if s < 0 else [np.c_[across, np.full(n, y_ - s * 0.04), np.full(n, tz + 0.0045)], *end]
        with at(p, (0, float(end[-1][4, 1]) + s * 0.002, float(end[-1][4, 2]) + 0.004)):
            p.lathe([(0.013, -0.062), (0.011, -0.03), (0.006, -0.018), (0.0085, -0.01), (0.0005, 0.0)], "wool", 7, tint=srgb("#a8843c", "wool"))
    m = len(rows_)
    patch(p, np.vstack(rows_), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m - 1) for i in range(n - 1)], "cloth_plain",
          [gold if (i in (1, n - 3) and 0 < j < m - 2) or j in (1, m - 3) else wine for j in range(m - 1) for i in range(n - 1)])  # a braid sewn on, a finger inside its edge
    # Ten places. One plate is not empty.
    spots = [(s * (half - 0.17), y0 + (y1 - y0) * (i + 0.5) / 4, 90 * -s) for i in range(4) for s in (-1, 1)] + [(0, y0 + 0.16, 180 - 180), (0, y1 - 0.16, 180)]
    seat = srgb("#7a2a30", "cloth_plain")
    for i, (x, y, yaw) in enumerate(spots):
        with at(p, (x, y, tz + 0.0045), {90: -90, -90: 90, 0: 0, 180: 180}[int(yaw)]):
            plate(p, 0.128, (0.6, 0.59, 0.56, 0), srgb("#a8843c", "trim"), 16)
            if i != 3:
                with at(p, (0, -0.005, 0.014), 20):
                    p.poly([(-0.045, -0.07, 0), (0.045, -0.07, 0), (0.02, 0.0, 0.05), (0.055, 0.08, 0.004), (-0.055, 0.08, 0.004), (-0.02, 0, 0.05)], "cloth_plain", srgb(RED if cm == "trim" else CREAM, "cloth_plain"))
            else:
                for q in range(3):  # slices of the bird, mash, beans
                    with at(p, (0.02 + 0.012 * q, 0.02 - 0.014 * q, 0.012 + 0.006 * q), 24 * q, pitch=5):
                        p.bevel_box((-0.032, -0.02, 0), (0.032, 0.02, 0.007), 0.003, "paint", srgb(("#c89a68", "#b88450", "#c8a074")[q]))
                ball(p, (-0.042, 0.02, 0.016), 0.028, "paint", srgb("#d8cc98"), 10, 5, 0.6)
                for q in range(6):
                    p.tube([(-0.03 + 0.012 * q, -0.045, 0.013), (-0.01 + 0.011 * q, -0.03, 0.018)], 0.0038, "paint", 5, srgb("#4f7a34"))
            for x_, long, what in ((-0.16, 0.19, "fork"), (0.155, 0.21, "knife"), (0.18, 0.18, "spoon")):
                with at(p, (x_, 0, 0.0006)):
                    clutter.cutlery(p, what, long)
            with at(p, (0.13, 0.15, 0)):
                goblet(p, 0.5 if i in (3, 5) else 0.0)
        hurry = c("tale") == "grace"  # everybody at once
        out = (0.2 if not hurry else 0.34 + 0.12 * ((i * 5) % 3) / 2) if i != 5 else 0.62
        cx, cy = x + math.copysign(out + 0.2, x) if abs(x) > 0.1 else x, y + (0 if abs(x) > 0.1 else (-0.3 if y < 2 else 0.46))
        way = {90: 90, -90: -90, 0: 180, 180: 0}[int(yaw)]
        if i == 8:  # the near end: pushed well back and aside, so one sees down the table
            cx, cy, way = 0.86, 0.5, 158
        with at(p, (cx, cy, 0), way + (27 if i == 5 else float(rng.uniform(-3, 3)) * (6 if hurry else 1))):
            chair(p, "queen", "walnut", dark, seat)
            if i == 5:  # the napkin of whoever got up
                puff(p, (-0.09, -0.08, 0.485), (0.1, 0.07, 0.515), 0.014, "cloth_plain", srgb(RED if cm == "trim" else CREAM, "cloth_plain"), 0.01, wob=0.012, skip="b")
    # Middle of the table
    my = (y0 + y1) / 2
    for i, y in enumerate((my - 0.62, my - 0.36, my + 0.36, my + 0.62)):
        with at(p, (0.05 * (-1) ** i, y, tz + 0.0045)):
            p.lathe(rounded([(0.047, 0.0), (0.048, 0.005), (0.04, 0.012), (0.015, 0.024), (0.011, 0.032), (0.0195, 0.052), (0.017, 0.066), (0.0095, 0.084), (0.012, 0.098), (0.0235, 0.112), (0.024, 0.1185), (0.0125, 0.1185)], 1), "chrome", 16, tint=srgb("#a87c34", "chrome"))
            with at(p, (0, 0, 0.115)):
                candle(c.a, c.name, (0.21, 0.15, 0.18, 0.24)[i], 0.0105, srgb("#a81418", "plastic"), 0.032, c.lit("candles") and (i != 2 or c.has("candle")))
    with at(p, (0, my, tz)):
        for i in range(16):
            q = i * 2.4
            spray(p, np.array([0, 0, 0.03]), np.array([math.cos(q), math.sin(q), 0.25 + 0.4 * (i % 3)]), 0.21, (0.6, 1.0, 0.64, 0), np.array([0, -1.5, 1.0]), "small", 0.35, 0, 1.4, 2, True)
        for i in range(9):
            q = i * 2.4 + 1
            ball(p, (0.09 * math.cos(q), 0.09 * math.sin(q), 0.07 + 0.03 * (i % 3)), 0.02, "chrome" if i % 3 else "paint", srgb("#a81418", "chrome") if i % 3 else srgb("#c8a020"), 11, 6)
    with at(p, (0.02, my - 0.95, tz + 0.002) if c("tale") != "grace" else (w * 0.82 + 0.1 - tx, d - 0.27, 0.822)):  # a pie, one slice gone
        k = 14
        an = np.arange(k) / k * 6.283 * 0.86 + 0.5
        p.lathe([(0.1, 0), (0.135, 0.035), (0.142, 0.036)], "metal", 14)
        crust = srgb("#a86a30")
        rim_ = np.c_[np.cos(an), np.sin(an)]
        v = np.vstack([[(0, 0, 0.044)], np.c_[rim_ * 0.115, np.full(k, 0.041)], np.c_[rim_ * 0.13, 0.043 + 0.004 * (np.arange(k) % 2)], np.c_[rim_ * 0.136, np.full(k, 0.034)]])
        f = [(0, 1 + i, 2 + i) for i in range(k - 1)] + [(1 + j * k + i, 1 + j * k + k + i, 2 + j * k + k + i, 2 + j * k + i) for j in range(2) for i in range(k - 1)]
        p.add(v, f, "paint", np.vstack([[dim(crust, 1.1)], np.tile(dim(crust, 0.95), (k, 1)), np.tile(dim(crust, 1.25), (k, 1)), np.tile(dim(crust, 0.7), (k, 1))]), smooth=True)
        for i in (0, k - 1):  # where the slice was: what is in it
            p.poly([(0, 0, 0.043), (0, 0, 0.012), (0.115 * rim_[i, 0], 0.115 * rim_[i, 1], 0.012), (0.125 * rim_[i, 0], 0.125 * rim_[i, 1], 0.041)][:: 1 if i else -1], "paint", srgb("#5a1c10"))
    p.pop()
    # The good china, behind glass
    with c.on("back", w * 0.36):
        china(c, 1.45, dark)
    with c.on("back", w * 0.82, 1.55):
        picture(p, 0.62, 0.5, "landscape", rng, "metal", srgb("#8a6a30", "metal"), 0.06)
    with c.on("back", w * 0.82, out=0.24):
        table(p, 0.8, 0.42, 0.82, "walnut", dark, legs="turned")
    with at(p, (w * 0.82, d - 0.24, 0.82)):
        with at(p, (-0.16 if c("tale") != "grace" else -0.24, 0, 0)):  # there the pie waits between the two
            ceramic(c.a, c.name, rng, 0.34, snowed=True)
        with at(p, (0.2 if c("tale") != "grace" else 0.33, -0.05, 0)):
            p.lathe([(0.06, 0), (0.07, 0.08), (0.03, 0.17), (0.025, 0.25), (0.035, 0.26)], "glass_dark", 9, tint=(1, 0.3, 0.25, 0))
    with c.on("right", d * 0.45, 1.6):
        picture(p, 0.7, 0.9, "old", rng, "walnut", border=0.06)
    with c.on("left", d * 0.5):
        door(p, mat="trim", dark=True, ajar=62)
    if c("wall", "damask") == "damask":  # the sprigs are printed on the paper now: only their dice are thrown
        for long in (c.w, c.d, c.d):
            n = int(long / 0.3)
            rng.random(sum((i + 0.5 + 0.5 * (j % 2)) * long / n <= long - 0.1 for i in range(n) for j in range(4)))
    chandelier(c, tx, my, 1.62)


def goblet(p: Mesh, wine: float) -> None:
    """A stem, a foot, a tulip of clear glass."""
    glass: Tint = (0.5, 0.51, 0.54, 0)
    p.lathe([(0.0315, 0.0012), (0.012, 0.004), (0.0036, 0.013), (0.0045, 0.055), (0.009, 0.08)], "chrome", 10, tint=(0.3, 0.31, 0.33, 0))
    bowl = [(0.004, 0.0785), (0.0175, 0.086), (0.03, 0.103), (0.0355, 0.125), (0.0345, 0.15), (0.0315, 0.168)]
    if wine:
        p.lathe([(0.004, 0.081), (0.0165, 0.0875), (0.0285, 0.1035), (0.0335, 0.12)], "glaze", 14, tint=srgb("#4a0a12", "glaze"))
        disc(p, (0, 0, 0.12), 0.0335, "glaze", srgb("#6a1220", "glaze"), 14)
        p.lathe([(0.0315, 0.1204), (0.0336, 0.1206)], "chrome", 14, tint=glass)
    glassware(p, bowl, 12, (-1.0, -2.2))


CHINA: tuple[tuple[float, int, float] | None, ...] = ((0.12, 1, 1.0), None, None, (0.128, 3, 1.0), (0.1, 0, 1.0), (0.118, 1, 1.32), (0.088, 2, 1.0), (0.106, 1, 1.0), (0.09, 1, 1.0), (0.115, 3, 1.0), (0.09, 1, 1.0), (0.104, 0, 1.0))
"""What leans on the dresser's shelves, from the lowest and from the left: radius, rim (gold, blue, red, plain), how much longer than high. None: taken out for tonight."""


def china(c: Room, wide: float, t: Tint) -> None:
    p, x, deep = c.p, wide / 2, -0.42
    p.box((-x, deep, 0.06), (x, 0, 0.86), "walnut", t, skip="kb")
    for i in range(4):
        x0 = -x + 0.02 + (wide - 0.04) * i / 4
        panel(p, x0 + 0.008, 0.1, x0 + (wide - 0.04) / 4 - 0.008, 0.66, "walnut", t, True, 1 if i % 2 == 0 else -1, deep)
        panel(p, x0 + 0.008, 0.69, x0 + (wide - 0.04) / 4 - 0.008, 0.83, "walnut", t, y=deep)
    p.bevel_box((-x - 0.03, deep - 0.03, 0.86), (x + 0.03, 0, 0.9), 0.01, "walnut", t)
    up, top = -0.33, 2.02
    quad(p, -x + 0.04, 0.9, x - 0.04, top, "walnut", dim(t, 0.45), -0.02)
    for s in (-1, 1):
        p.box((min(s * (x - 0.05), s * x), up, 0.9), (max(s * (x - 0.05), s * x), 0, top), "walnut", t, skip="kb")
    p.box((-x - 0.04, up - 0.04, top), (x + 0.04, 0, top + 0.07), "walnut", t, skip="k")
    with at(p, (0, up, top + 0.07)):  # broken pediment
        for s in (-1, 1):
            slab(p, [(s * u * x, v) for u, v in ((0.1, 0), (0.98, 0), (0.75, 0.05), (0.4, 0.09), (0.2, 0.17), (0.1, 0.15))][::s], 0.04, "walnut", t)
        ball(p, (0, 0.02, 0.06), 0.045, "walnut", t, 8, 4)
    for i in range(5):
        x0 = -x + 0.05 + (wide - 0.1) * i / 4
        p.box((x0 - 0.016, up - 0.003, 0.9), (x0 + 0.016, up + 0.03, top), "walnut", t, skip="kbt")
    for j, z in enumerate((0.9, 1.28, 1.64)):
        if j:
            p.box((-x + 0.05, up + 0.03, z - 0.015), (x - 0.05, -0.02, z), "walnut", t, skip="klr")
        for i in range(4):
            cx = -x + 0.05 + (wide - 0.1) * (i + 0.5) / 4
            one = CHINA[(j * 4 + i) % len(CHINA)]
            if one:  # leaning in the groove
                r, blue, oval = one
                with at(p, (cx, -0.055, z + r * 0.985 + 0.006), pitch=80, scale=(oval, 1, 1)):
                    p.lathe([(r, 0.016), (r * 0.93, 0.015), (r * 0.62, 0.005)], "glaze", 16, tint=srgb(("#a8843c", "#5a78a0", "#8c3a34", "#e8e0cc")[blue], "glaze"))
                    disc(p, (0, 0, 0.005), r * 0.625, "glaze", (1, 1, 0.97, 0), 16)
                    if blue == 3:  # a plain one, with a thin line of gold
                        p.lathe([(r * 0.93, 0.0162), (r * 0.89, 0.0145)], "glaze", 16, tint=srgb("#a8843c", "glaze"))
            elif j == 0:  # their place is empty: they are on the table. What was behind them stays: a few saucers
                for q in range(3 + i):
                    p.lathe([(0.03, 0.002), (0.066, 0.009), (0.067, 0.011), (0.03, 0.005)], "glaze", 12, (cx, -0.12, z + 0.006 * q), (1, 1, 0.97, 0))
            for s in (-1, 1):
                with at(p, (cx + s * 0.075, -0.2, z)):
                    if j == 1:
                        goblet(p, 0)
                    elif j == 0:
                        p.lathe([(0.02, 0), (0.036, 0.015), (0.043, 0.035), (0.045, 0.055), (0.041, 0.054)], "glaze", 9, tint=(1, 1, 0.97, 0))
    if c.lit("cabinet"):
        quad(p, -x + 0.2, top - 0.02, x - 0.2, top - 0.005, "lit", glow("#ffc880", 2.0), up + 0.06)
        for s in (-0.35, 0.35):
            c.a.lamp("ceiling", (s, up + 0.13, top - 0.05), 0.045, room=c.name, size=0.03)


def chandelier(c: Room, x: float, y: float, z: float) -> None:
    """Brass, six arms, flame bulbs."""
    p, brass = c.p, srgb("#b08a40", "chrome")
    with at(p, (x, y, z)):
        p.lathe(rounded([(0.001, -0.02), (0.014, -0.005), (0.01, 0.012), (0.055, 0.07), (0.02, 0.115), (0.032, 0.15), (0.012, 0.19), (0.022, 0.3), (0.006, 0.36)], 2), "chrome", 9, tint=brass)
        p.tube([(0, 0, 0.35), (0, 0, c.h - z)], 0.006, "chrome", 4, brass, caps=False)
        for i in range(6):
            q = i * math.pi / 3 + 0.3
            u = np.array([math.cos(q), math.sin(q), 0])
            p.tube([u * r_ + (0, 0, z_) for r_, z_ in ((0.03, 0.1), (0.08, 0.04), (0.16, 0.012), (0.24, 0.04), (0.27, 0.1))], 0.0065, "chrome", 5, brass, caps=False)
            with at(p, u * 0.27 + (0, 0, 0.1)):
                p.lathe([(0.008, -0.012), (0.034, 0.008), (0.0105, 0.006)], "chrome", 8, tint=brass)
                p.lathe([(0.0105, 0.006), (0.0098, 0.09)], "plastic", 6, tint=srgb("#d8ccb0", "plastic"))
                if c.lit("chandelier"):
                    flame_bulb(p, 0.09)
        if c.lit("chandelier"):
            for i in range(3):
                q = i * 2 * math.pi / 3 + 0.3 + math.pi / 6
                c.a.lamp("ceiling", (0.25 * math.cos(q), 0.25 * math.sin(q), 0.22), 0.13, room=c.name, size=0.03)


def bed(c: Room, wide: float, long: float, quilt: str, head: str = "oak", board: Tint = PLAIN, z: float = 0.52, slept: bool = True, pillows: int = 2) -> None:
    """Head against a wall at y 0, foot toward -y. One corner of the quilt is thrown back."""
    p, rng = c.p, c.rng
    x = wide / 2
    p.box((-x, -long, 0.07), (x, 0, 0.3), head or "oak", board, skip="bk")
    puff(p, (-x + 0.01, -long + 0.01, 0.28), (x - 0.01, 0, z - 0.03), 0.05, "plaster", (0.55, 0.54, 0.52, 0), skip="bk")
    sets = {
        "patch": ("#8c2a2c", "#d0c4a4", "#34507a", "#a87838", "#5a7048", "#c8b890", "#7a3a48"),
        "stars": ("#2a4468", "#d0c8b4", "#2a4468", "#a03030"),
        "plain": ("#3f5e44", "#3f5e44"),
        "space": ("#1c2c5a", "#2f4a8a", "#1c2c5a", "#b88a2a", "#8a2a2a"),
        "horses": ("#b06a78", "#d8c4b4", "#8a4a5c", "#d8c4b4"),
        "dinosaurs": ("#2f6a4a", "#c8a040", "#2f6a4a", "#b05a28"),
    }[quilt]
    dyes = [srgb(k, "cloth_plain") for k in sets]
    over, y0 = 0.3, -0.52
    patches = 14  # across; each is one cell, or four where that is still a hand wide
    n = patches * (2 if wide > 1.2 else 1)
    m = round(n * (long + 0.24 + y0) / (2 * (x + over)))
    seed = int(wide * 100 + len(quilt))
    # It lies on a mattress with somebody's hollow in it, comes down over the sides, and the corner nearest the pillow is folded back.
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1))
    s, t = (1 - u * 2) * (x + over), v * (long + 0.24 + y0)
    q = np.stack([s, y0 - t, np.full(u.shape, z + 0.03) - 0.4 * np.clip(np.abs(s) - x, 0, 1) - 0.4 * np.clip(t - (long + y0), 0, 1)], -1)
    if slept:
        a, b = np.clip((0.4 - u) / 0.4, 0, 1), np.clip((0.34 - v) / 0.34, 0, 1)
        turn = a * b
        q[..., 1] -= turn * 0.7
        q[..., 0] -= turn * 0.16
        q[..., 2] += 0.05 * np.sin(np.clip(turn * 2.2, 0, 1) * math.pi) + 0.03 * (turn > 0)
    slab_ = np.array([(a, b, e) for e in (0.2, z - 0.02) for a, b in ((-x, -long), (x, -long), (x, 0), (-x, 0))])
    rest = np.stack([(x + over - s) * 1.03, t * 1.03], -1)
    y = fall(q, rest, np.zeros(u.shape, bool), onto=(slab_, [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]), floor=0.02, seconds=1.2, stiff=0.3, thick=0.012, rub=0.8, seed=seed)
    y[..., 0] = np.clip(y[..., 0], -x - 0.055, x + 0.055)  # a wall may stand beside it
    y[..., 2] += 0.007 * np.sin(s * 11 + t * 3) * np.sin(t * 8 + s * 2) * (np.abs(s) < x)

    def tone(i: int, j: int) -> Tint:
        k_ = 2 if wide > 1.2 else 1
        i, j = i // k_, j // k_
        if quilt == "plain":
            return dim(dyes[0], 1.1 if (i + j) % 2 else 0.95)
        if (i + j) % 2:  # every other patch plain, the rest in runs along the slant, as they came out of the rag bag
            return dim(dyes[1], 1.0 if (i // 2 + j) % 3 else 0.86)
        k = ((i + j) // 2 + (i - j) // 6) % (len(dyes) - 1)
        return dyes[k if k < 1 else k + 1]

    sheets(p, y, rest, "cloth_plain", tone)
    for k in range(pillows):
        px = (k - (pillows - 1) / 2) * (wide / pillows)
        w = min(0.62, wide / pillows - 0.06)
        with at(p, (px, -0.43, z + 0.03), float(rng.uniform(-6, 6)), pitch=-62):
            puff(p, (-w / 2, -0.055, 0), (w / 2, 0.055, 0.4), 0.052, "plaster", (0.62, 0.61, 0.58, 0), 0.05, 3, wob=0.012, seed=k)
    if head:
        p.box((-x - 0.03, -0.05, 0.1), (x + 0.03, 0, 1.0), head, board, skip="kb")
        p.bevel_box((-x - 0.04, -0.065, 0.985), (x + 0.04, 0.0, 1.02), 0.01, head, board)
        n = max(2, round(wide / 0.45))
        for i in range(n):
            panel(p, -x + wide * i / n + 0.02, 0.62, -x + wide * (i + 1) / n - 0.02, 0.94, head, board, y=-0.05)
        for s in (-1, 1):
            p.lathe([(0.04, 0.0), (0.04, 1.03), (0.026, 1.05), (0.03, 1.07), (0.046, 1.1), (0.04, 1.135), (0.016, 1.155), (0.0005, 1.16)], head, 9, (s * (x + 0.02), -0.03, 0), board)


def digits(p: Mesh, text: str, tall: float, hue: str, much: float) -> None:
    """Lit figures, seven bars each, facing -y."""
    seg = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
    w, t, x = tall * 0.5, tall * 0.13, 0.0
    where = {"a": (0, tall - t, w, tall), "b": (w - t, tall / 2, w, tall), "c": (w - t, 0, w, tall / 2), "d": (0, 0, w, t), "e": (0, 0, t, tall / 2), "f": (0, tall / 2, t, tall), "g": (0, tall / 2 - t / 2, w, tall / 2 + t / 2)}
    for ch in text:
        if ch == ":":
            for z in (0.3, 0.62):
                quad(p, x, tall * z, x + t, tall * z + t, "lit", glow(hue, much))
            x += t * 2.6
            continue
        for s in seg.get(ch, ""):
            a, b, e, f = where[s]
            quad(p, x + a, b, x + e, f, "lit", glow(hue, much))
        x += w * 1.45


def burning(p: Mesh, y: float, z0: float, fire: str, seed: int) -> None:
    """What lies in a fireplace whose front is at y and whose floor at z0: ash, a bed of embers on an iron grate, logs charred and split with light in their cracks and white ash on their backs. The flames
    themselves are the page's (src/world/flames.ts): they stand where the `fire` lamp says. fire: burning, embers, out."""
    rng = np.random.default_rng(seed)
    alive = fire != "out"
    iron: Tint = (0.05, 0.048, 0.046, 0)
    for i in range(5):  # the grate, its bars turned up in front
        x = -0.26 + 0.13 * i
        p.tube([(x, y + 0.27, z0 + 0.05), (x, y + 0.06, z0 + 0.045), (x, y + 0.035, z0 + 0.1)], 0.009, "metal", 5, iron)
    for yy, z in ((0.08, 0.036), (0.24, 0.038)):
        p.tube([(-0.29, y + yy, z0 + z), (0.29, y + yy, z0 + z)], 0.009, "metal", 5, iron)
    for x in (-0.25, 0.25):
        p.tube([(x, y + 0.08, z0), (x, y + 0.08, z0 + 0.04)], 0.009, "metal", 4, iron, caps=False)

    def heap(x0: float, x1: float, a: float, b: float, nu: int, nv: int, z: float, tall: float, bumps: float) -> tuple[np.ndarray, list, np.ndarray]:
        u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
        rise = (np.sin(u * math.pi).clip(0) * np.sin(v * math.pi).clip(0)) ** 0.5
        q = np.c_[x0 + (x1 - x0) * u + rng.normal(0, 0.006, len(u)), a + (b - a) * v + rng.normal(0, 0.005, len(u)), z + rise * (tall + rng.uniform(-bumps, bumps, len(u)))]
        n = nu + 1
        return q, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)], rise

    v, f, rise = heap(-0.4, 0.4, y + 0.004, y + 0.33, 10, 5, z0 - 0.003, 0.024, 0.01)
    p.add(v, f, "concrete", np.c_[np.outer(rng.uniform(0.3, 0.62, len(v)) * (0.5 + 0.5 * rise), (0.62, 0.6, 0.58)), np.zeros(len(v))], smooth=True)
    if alive:
        v, f, rise = heap(-0.27, 0.27, y + 0.055, y + 0.27, 10, 4, z0 + 0.052, 0.04, 0.014)
        hot = np.clip(rng.uniform(-0.25, 1.0, len(v)), 0, 1) ** 1.6 * rise * (1.0 if fire == "burning" else 0.6)
        p.add(v, f, "lit", np.c_[0.9 * np.ones(len(v)), 0.05 + 0.24 * hot, 0.006 + 0.03 * hot, np.clip((0.04 + 1.5 * hot) / 8, 0, 1)], smooth=True)
    # Logs: round and rough, charred in blocks, white ash on their backs, light underneath and in their cracks.
    char, ash = np.array((0.05, 0.04, 0.036)), np.array((1.0, 0.97, 0.93))
    logs = [((-0.32, y + 0.1, z0 + 0.128), (0.3, y + 0.125, z0 + 0.12), 0.054), ((-0.27, y + 0.22, z0 + 0.12), (0.3, y + 0.205, z0 + 0.135), 0.052), ((-0.2, y + 0.115, z0 + 0.222), (0.24, y + 0.2, z0 + 0.206), 0.044)]
    for q0, q1, r in logs:
        q0_, q1_ = np.array(q0), np.array(q1)
        n, sides = 12, 12
        a = np.arange(sides + 1) / sides * 2 * math.pi - math.pi / 2  # it begins and ends underneath
        rough = 1 + 0.05 * np.sin(a[:-1] * 3 + r * 200)[None, :] + rng.uniform(-0.045, 0.045, (n + 1, sides))
        rough *= np.r_[0.95, np.ones(n - 1), 0.93][:, None]
        rough = np.c_[rough, rough[:, :1]]
        s = np.linspace(0, 1, n + 1)
        c = q0_ + np.outer(s, q1_ - q0_) + np.c_[s * 0, 0.006 * np.sin(s * 7 + r * 50), 0.009 * np.sin(s * 5 + r * 90)]
        v = np.stack([np.broadcast_to(c[:, None, 0], rough.shape), c[:, None, 1] + r * rough * np.cos(a), c[:, None, 2] + r * rough * np.sin(a)], -1)
        up = np.sin(a)[None, :]
        white = np.clip((up - 0.2) * 1.3, 0, 1) * rng.uniform(0.0, 1.0, rough.shape) ** 0.7 * (1 if alive else 0.35)
        dark = char * (1 if alive else 6) * rng.uniform(0.5, 1.7, (*rough.shape, 1))
        bark = np.concatenate([dark + (ash * 0.4 - dark) * white[..., None], np.zeros((*rough.shape, 1))], -1)
        glow_ = np.clip(rng.uniform(-0.5, 1.0, rough.shape), 0, 1) ** 1.3 * np.clip(-0.1 - up, 0, 1) * np.sin(s * math.pi)[:, None] ** 0.4 * (1.0 if fire == "burning" else 0.55)
        hot = np.stack([0.95 * np.ones(rough.shape), 0.07 + 0.26 * glow_, 0.007 + 0.03 * glow_, np.clip((0.006 + 2.2 * glow_) / 8, 0, 1)], -1)
        k = sides + 1
        cell = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n) for i in range(sides)]
        under = [math.sin((a[i] + a[i + 1]) / 2) < -0.45 for _ in range(n) for i in range(sides)]
        flat_ = v.reshape(-1, 3)
        uv = np.c_[np.tile(a * r * 2, n + 1), np.repeat(s * 0.6, k)]
        p.add(flat_, [g for g, low in zip(cell, under) if not (low and alive)], "bark_maple", bark.reshape(-1, 4), uv, smooth=True)
        if alive:
            p.add(flat_, [g for g, low in zip(cell, under) if low], "lit", hot.reshape(-1, 4), smooth=True)
            for j in range(9):  # cracks along and across, on the side one sees
                u, turn, long = float(rng.uniform(0.08, 0.86)), float(rng.uniform(math.pi * 0.98, math.pi * 1.27)), float(rng.uniform(0.03, 0.1))
                e = np.linspace(0, 1, 5)
                mid = np.stack([np.interp(u + e * long / 0.6, s, c[:, m]) for m in range(3)], -1)
                b, g = turn + 0.07 * np.sin(e * 7 + j), (0.0028 * np.sin(e * math.pi) + 0.0003) / r
                strip = np.vstack([mid + r * 1.045 * np.c_[e * 0, np.cos(b + w * g), np.sin(b + w * g)] for w in (-1, 1)])
                heat = float(rng.uniform(0.25, 1.0)) * (1.0 if fire == "burning" else 0.5)
                p.add(strip, [(i + 1, i, 5 + i, 6 + i) for i in range(4)], "lit", (1.0, 0.09 + 0.22 * heat, 0.008 + 0.03 * heat, min(1.0, 1.9 * heat / 8)), smooth=True)
        for j, turn in ((0, 1), (n, -1)):  # sawn ends, burnt
            ring_ = v[j, :-1]
            mid = ring_.mean(0) + (-0.004 if j == 0 else 0.004, 0, 0)
            tone = np.array([(0.2, 0.155, 0.125, 0) if alive else (0.62, 0.52, 0.42, 0)] + [(0.06, 0.05, 0.045, 0) if alive else (0.4, 0.33, 0.27, 0)] * sides)
            p.add(np.vstack([[mid], ring_]), [(0, 1 + i, 1 + (i + 1) % sides)[::-turn] for i in range(sides)], "wood_raw", tone, smooth=True)


def drawers(p: Mesh, wide: float, tall: float, mat: str, t: Tint, rows: int = 3, deep: float = 0.45, across: int = 2, open_: int = -1) -> None:
    """A chest, back at y 0; one drawer may be pulled out a hand's breadth."""
    x = wide / 2
    p.box((-x, -deep, 0.05), (x, 0, tall - 0.03), mat, t, skip="kbt")
    p.bevel_box((-x - 0.02, -deep - 0.02, tall - 0.03), (x + 0.02, 0, tall), 0.01, mat, t)
    p.box((-x - 0.008, -deep - 0.008, 0), (x + 0.008, 0, 0.065), mat, dim(t, 0.85), skip="kbt")
    n = 0
    for j in range(rows):
        for i in range(across):
            x0, x1 = -x + 0.02 + (wide - 0.04) * i / across, -x + 0.02 + (wide - 0.04) * (i + 1) / across
            z0, z1 = 0.08 + (tall - 0.14) * j / rows, 0.08 + (tall - 0.14) * (j + 1) / rows
            pull = 0.12 if n == open_ else 0
            if pull:
                p.box((x0 + 0.01, -deep - pull, z0 + 0.01), (x1 - 0.01, -deep, z1 - 0.02), mat, dim(t, 0.8), skip="k")
                puff(p, (x0 + 0.05, -deep - pull + 0.02, z1 - 0.05), (x1 - 0.1, -deep, z1 + 0.02), 0.02, "wool", srgb("#a83a34", "wool"), 0.01, wob=0.01)
            panel(p, x0 + 0.006, z0 + 0.006, x1 - 0.006, z1 - 0.006, mat, t, y=-deep - pull)
            with at(p, ((x0 + x1) / 2, -deep - pull - 0.022, (z0 + z1) / 2), pitch=90):
                p.lathe([(0.013, 0), (0.008, 0.006), (0.008, 0.014), (0.017, 0.022), (0.012, 0.031), (0.0005, 0.033)], "chrome", 7, tint=srgb("#b08a40", "chrome"))
            n += 1


def bedroom(c: Room) -> None:
    p, w, d, rng = c.p, c.w, c.d, c.rng
    c.shell("sage", "beige")
    c.dress("drapes", "#a8b09a")
    wood: Tint = (0.44, 0.34, 0.27, 0)
    bx = w * 0.44
    with c.on("back", bx):
        bed(c, 1.55, 2.0, c("quilt", "patch"), "oak", wood)
        with at(p, (0, 0, 1.62)):
            picture(p, 0.75, 0.52, "sea", rng, "metal", srgb("#8a6a30", "metal"), 0.05)
    for s, key, base in ((-1, "left", "white"), (1, "right", "white")):
        x = bx + s * 1.1
        if not 0.25 < x < w - 0.25:
            continue
        with at(p, (x, d, 0)):
            drawers(p, 0.46, 0.58, "oak", wood, 2, 0.4, 1)
        with at(p, (x, d - 0.2, 0.58)):
            if s > 0 and c("tree", "ceramic") == "ceramic":
                ceramic(c.a, c.name, rng, 0.4)
            else:
                lamp_table(c.a, c.name, base, 0.6, 0.42, c.lit(key), "#ffc890")
        with at(p, (x + 0.12, d - 0.36, 0.58), -12):
            if s < 0:  # spectacles on a book
                p.box((-0.07, -0.05, 0), (0.07, 0.055, 0.035), "paper", srgb("#23384f", "paper"), skip="b")
                for e in (-0.028, 0.028):
                    p.lathe([(0.02, 0.0365), (0.02, 0.0395)], "metal", 8, (e, 0, 0), srgb("#a8843c", "metal"))
            else:
                p.box((-0.08, -0.03, 0), (0.08, 0.05, 0.055), "walnut", skip="b")
                quad(p, -0.066, 0.01, 0.066, 0.046, "plastic", srgb("#0c0c0e", "plastic"), -0.031)
                with at(p, (-0.043, -0.032, 0.015)):
                    digits(p, "2:17", 0.025, "#ff1808", 3)
    # Opposite: chest of drawers with its mirror along the left wall
    with c.on("left", d * 0.34):
        drawers(p, 1.05, 0.82, "oak", wood, 3, 0.44, 2, open_=3)
    tk = c("tree", "ceramic")
    with c.on("left", d * 0.34, 0.82, 0.2):
        with at(p, (-0.32, 0.02, 0), 14, pitch=-10):
            picture(p, 0.17, 0.22, "family", rng, "metal", srgb("#a8843c", "metal"), 0.018)
        with at(p, (-0.1, -0.1, 0)):
            p.lathe([(0.02, 0), (0.028, 0.03), (0.01, 0.07), (0.016, 0.09)], "glass_dark", 7, tint=(1, 0.6, 0.3, 0))
    if tk == "small":
        c.xmas(0.24, d * 0.34 - 0.2, "small", 0.85, z=0.82)
    with c.on("left", d * 0.34, 1.05):
        put(p, borrow("mirror"), (0, -0.02, 0), scale=1.15)
    if c("quilt", "patch") == "patch":  # what hangs on the wardrobe door, for whoever has to put it on tonight
        with c.on("right", d * 0.52):
            door(p, mat="oak", tint=wood, w=0.7)
            with at(p, (0, -0.03, 1.78)):
                red, fur = srgb("#96141a", "cloth_plain"), (0.7, 0.67, 0.6, 0)
                coat(p, red, 0.92, rng, 0.52)
                n = 9  # fur along the hem and down the front, lying on the cloth
                hem = [(-0.28 + 0.56 * i / (n - 1), -(0.06 + 0.1 * math.sin(i / (n - 1) * math.pi)) - 0.01, -0.9) for i in range(n)]
                p.tube(hem, 0.034, "wool", 6, fur)
                p.tube([(0, -0.07, -0.05), (0, -0.14, -0.2), (0, -0.155, -0.5), (0, -0.165, -0.89)], 0.022, "wool", 6, fur, caps=False)
                p.tube([(x * 0.93, y, -0.56) for x, y, _ in hem], 0.022, "plastic", 5, srgb("#141414", "plastic"), caps=False)
                p.box((-0.04, -0.2, -0.59), (0.04, -0.17, -0.53), "chrome", srgb("#b08a30", "chrome"), skip="k")
                for sx in (-1, 1):
                    p.tube([(sx * 0.287, -0.092, -0.58), (sx * 0.285, -0.094, -0.64)], 0.055, "wool", 7, fur)
                p.tube([(-0.02, -0.07, 0.03), (0.0, -0.11, -0.03), (0.07, -0.13, -0.1), (0.12, -0.13, -0.2)], [0.085, 0.07, 0.04, 0.015], "cloth_plain", 7, dim(red, 1.15), caps=False)
                p.tube([(-0.09, -0.06, 0.03), (0.0, -0.15, 0.02), (0.09, -0.06, 0.03)], 0.026, "wool", 6, fur)
                ball(p, (0.125, -0.13, -0.225), 0.03, "wool", fur, 6, 4)
        for i, yaw in enumerate((-96, -78)):
            with at(p, (w - 0.24, d * 0.52 - 0.1 + 0.17 * i, 0), yaw, scale=1.1):
                boot(p, srgb("#141414", "plastic"))
    else:
        with c.on("right", d * 0.42):
            door(p, ajar=48, dark=True)
    with c.on("back", bx, 1.12, 0.06):  # minis wound along the headboard
        pts = [(x, 0, 0.03 * math.sin(x * 9)) for x in np.linspace(-0.8, 0.8, 17)]
        p.tube(pts, 0.0028, "rubber", 3, (0.3, 0.5, 0.3, 0), caps=False)
        for i, q in enumerate(pts):
            c.a.bulb("mini", ("red", "amber", "green", "blue", "pink")[i % 5] if c("lights", "multi") == "multi" else "white", (q[0], -0.012, q[2]), (0.2 * (-1) ** i, -0.6, -0.6), string=33)
    with at(p, (w * 0.86, d * 0.78, 0), -68):
        put(p, borrow("rocker"))
        with at(p, (0.02, 0.02, 0.42)):
            afghanlet(p, ("#2a4468", "#d0c8b4", "#a03030", "#c89030"))
    with at(p, (bx + 1.02, d - 1.5, 0), 100):
        slippers(p, srgb("#b06a78", "wool"))
    for i, x in enumerate((w * 0.2, w * 0.27)):  # last minute wrapping, on the floor by the window side of the bed
        with at(p, (x + 0.95, 1.42 - 0.1 * i, 0), 20 * i - 15):
            present(p, 0.3, 0.22, 0.12 + 0.05 * i, rng, 1 + i, bow=bool(i))
    with at(p, (bx - 0.2, d - 1.55, 0.54), 24):  # paper, scissors, tape on the quilt
        p.tube([(-0.3, 0.12, 0.03), (0.32, 0.12, 0.03)], 0.03, "paper", 8, srgb("#a8262a", "paper"))
        level(p, -0.25, -0.2, 0.25, 0.12, 0.022, "paper", srgb("#a8262a", "paper"))
        with at(p, (0.02, -0.02, 0.024)):
            present(p, 0.2, 0.15, 0.07, rng, 2, bow=False)
        for s in (-1, 1):
            p.tube([(0.3, -0.1, 0.03), (0.3 + s * 0.03, -0.02, 0.03)], 0.005, "chrome", 3, caps=False)
    if c.lit("tv") and c("tree", "ceramic") == "ceramic":
        c.a.sound("music", (bx, d - 0.2, 0.7))


def afghanlet(p: Mesh, colours: tuple[str, ...]) -> None:
    """A small blanket thrown over the seat and arm of a chair."""
    dyes = [srgb(c, "wool") for c in colours]
    cells(p, lambda u, v: np.c_[-0.24 + 0.48 * u, -0.3 + 0.42 * v, np.where(v < 0.2, (v - 0.2) * 1.1, 0.0) + 0.02 + 0.02 * np.sin(u * 9 + v * 5)], 8, 8, "wool", lambda i, j: dyes[0] if i % 3 == 2 or j % 3 == 2 else dyes[1 + (i // 3 + j // 3) % (len(dyes) - 1)])


def poster(p: Mesh, w: float, h: float, kind: str, rng: np.random.Generator) -> None:
    """Ours, of no film and no band: a rocket, a ringed planet, a horse, a long-necked dinosaur. One corner has come loose."""
    ink = lambda s: srgb(s, "paper")
    ground = {"rocket": "#14204a", "planet": "#1c1430", "horse": "#8fa8b8", "dinosaur": "#c8a868", "volcano": "#4a2438"}[kind]
    p.poly([(-w / 2, 0, -h / 2), (w / 2 - 0.05, 0, -h / 2), (w / 2, 0, -h / 2 + 0.05), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], "paper", ink(ground))
    p.poly([(w / 2 - 0.05, -0.001, -h / 2), (w / 2, -0.001, -h / 2 + 0.05), (w / 2 - 0.05, -0.022, -h / 2 + 0.05)], "paper", (0.95, 0.92, 0.85, 0))
    k = min(w, h)
    draw = lambda pts, tint, y=-0.002: p.poly([(a * k, y, b * k) for a, b in pts], "paper", ink(tint))
    if kind in ("rocket", "planet"):
        for _ in range(14):
            a, b = rng.uniform(-0.46, 0.46) * w, rng.uniform(-0.46, 0.46) * h
            quad(p, a - 0.004, b - 0.004, a + 0.004, b + 0.004, "paper", (1, 1, 0.9, 0), -0.001)
    if kind == "rocket":
        draw([(-0.1, -0.35), (0.1, -0.35), (0.12, 0.1), (0.0, 0.42), (-0.12, 0.1)], "#d0ccc0")
        draw([(-0.1, -0.35), (-0.1, -0.1), (-0.26, -0.4)], "#b02820")
        draw([(0.1, -0.35), (0.26, -0.4), (0.1, -0.1)], "#b02820")
        draw([(-0.07, -0.37), (0, -0.62), (0.07, -0.37)], "#e09020")
        disc_front(p, 0, -0.003, 0.06 * k, 0.05 * k, ink("#2a5a9a"), 9, "paper")
    elif kind == "planet":
        disc_front(p, 0, -0.002, 0, 0.27 * k, ink("#c87838"), 16, "paper")
        draw([(-0.26, 0.02), (0.26, 0.06), (0.25, 0.13), (-0.24, 0.1)], "#e0a868", -0.003)
        draw([(-0.48, -0.14), (-0.44, -0.17), (0.48, 0.14), (0.44, 0.17)], "#d8c8a0", -0.004)
    elif kind == "horse":
        quad(p, -w / 2, -h / 2, w / 2 - 0.06, -h * 0.22, "paper", ink("#5a7a48"), -0.001)
        body = "#5a3018"
        draw([(-0.28, -0.12), (0.12, -0.12), (0.16, 0.08), (0.0, 0.05), (-0.26, 0.08), (-0.32, 0.0)], body)
        draw([(0.05, 0.04), (0.16, 0.0), (0.3, 0.25), (0.2, 0.33)], body)
        draw([(0.2, 0.33), (0.24, 0.2), (0.42, 0.16), (0.42, 0.22), (0.27, 0.36)], body)
        for a, b in ((-0.27, -0.32), (-0.19, 0.06), (0.03, 0.1), (0.11, 0.2)):
            draw([(a, -0.1), (a + 0.0 + 0.1 * b, -0.42), (a + 0.04 + 0.1 * b, -0.42), (a + 0.05, -0.1)], body)
        draw([(-0.3, 0.05), (-0.44, -0.2), (-0.36, -0.18), (-0.27, 0.0)], "#22120a")
        draw([(0.04, 0.06), (0.18, 0.35), (0.1, 0.24)], "#22120a", -0.003)
    else:
        quad(p, -w / 2, -h / 2, w / 2 - 0.06, -h * 0.3, "paper", ink("#6a5a2a"), -0.001)
        body = "#3a6a3a" if kind == "dinosaur" else "#7a4a28"
        draw([(-0.2, -0.22), (0.16, -0.22), (0.2, -0.05), (0.02, 0.06), (-0.16, 0.02)], body)
        draw([(0.12, -0.06), (0.2, -0.1), (0.32, 0.26), (0.26, 0.28)], body)
        draw([(0.25, 0.25), (0.42, 0.24), (0.4, 0.3), (0.28, 0.33)], body)
        draw([(-0.18, -0.02), (-0.46, -0.3), (-0.17, -0.18)], body)
        for a in (-0.18, -0.06, 0.05, 0.12):
            draw([(a, -0.2), (a, -0.38), (a + 0.06, -0.38), (a + 0.07, -0.2)], body)


def kidsroom(c: Room) -> None:
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("navy", "blue")
    c.dress("drapes", "#c8b48c")
    theme = c("theme", "space")
    wood: Tint = (0.46, 0.36, 0.28, 0) if theme != "horses" else (0.9, 0.87, 0.8, 0)
    mat = "oak" if theme != "horses" else "plastic"
    bunk = c("bed", "single") == "bunk"
    with at(p, (0.04, d - 0.52, 0), 90):  # along the back wall, head at the left
        pass
    with c.on("left", d - 0.56):
        bed(c, 0.98, 1.95, theme, "" if bunk else mat, wood, z=0.46 if bunk else 0.52, pillows=1)
    if bunk:
        for x in (0.05, 1.97):
            for y in (d - 1.06, d - 0.05):
                p.box((x - 0.035, y - 0.035, 0), (x + 0.035, y + 0.035, 1.72), "oak", wood, skip="b")
        p.box((0.05, d - 1.08, 1.2), (1.97, d - 1.05, 1.36), "oak", wood)
        p.box((0.05, d - 1.08, 1.5), (1.97, d - 1.05, 1.56), "oak", wood)
        level(p, 0.05, d - 1.05, 1.97, d - 0.03, 1.28, "cloth_plain", (0.9, 0.86, 0.78, 0))
        p.poly([(0.05, d - 1.05, 1.2), (0.05, d, 1.2), (1.97, d, 1.2), (1.97, d - 1.05, 1.2)], "oak", dim(wood, 0.7))
        with at(p, (1.0, d - 0.52, 1.3)):
            puff(p, (-0.9, -0.5, 0), (0.93, 0.48, 0.17), 0.08, "cloth_plain", srgb("#b05a28", "cloth_plain"), 0.02, 2, wob=0.015, skip="b")
        for i in range(5):
            p.tube([(1.45, d - 1.12, 0.3 + 0.26 * i), (1.85, d - 1.12, 0.3 + 0.26 * i)], 0.015, "oak", 5, wood, caps=False)
        for x in (1.45, 1.85):
            p.tube([(x, d - 1.14, 0), (x, d - 1.1, 1.55)], 0.018, "oak", 5, wood, caps=False)
    z = 0.5 if bunk else 0.56
    for x, y, k, t, yaw, tie in ((0.72, d - 0.3, 1.0, "#8a5a30", 20, "#a02020"), (1.05, d - 0.33, 0.72, "#d0c4a8", -8, ""), (1.3, d - 0.28, 0.82, "#5a3420", 8, "#1e4a30")):
        with at(p, (x, y, z), yaw):
            bear(p, srgb(t, "wool"), k, srgb(tie, "cloth_plain") if tie else None, fine=0)
    # Glow stars, stuck up by someone standing on the bed
    n = 0
    for _ in range(26):
        x, zz, r = float(rng.uniform(0.2, w - 0.9)), float(rng.uniform(1.55, h - 0.1)), float(rng.uniform(0.018, 0.045))
        if bunk and zz < 1.75:
            continue
        with c.on("back", x, zz, 0.006), at(p, roll=float(rng.uniform(0, 72))):
            star(p, r, "lit", glow("#7dff9a", 0.35 if n % 3 else 0.6))
        n += 1
    for _ in range(16):
        x, y = float(rng.uniform(0.3, w - 0.3)), float(rng.uniform(0.8, d - 0.2))
        with at(p, (x, y, h - 0.004), float(rng.uniform(0, 72)), pitch=90):
            star(p, float(rng.uniform(0.02, 0.045)), "lit", glow("#7dff9a", 0.4))
    pics = {"space": ("rocket", "planet"), "horses": ("horse", "planet"), "dinosaurs": ("dinosaur", "volcano")}[theme]
    if not bunk:
        for i, (x, w_, h_) in enumerate(((w * 0.17, 0.42, 0.58), (w * 0.47, 0.6, 0.44))):
            with c.on("back", x, 1.38 - 0.02 * i, 0.004), at(p, roll=(-1.5, 2)[i]):
                poster(p, w_, h_, pics[i], rng)
    with c.on("left", d * 0.42, 1.4, 0.004):
        poster(p, 0.6, 0.44, pics[0 if bunk or theme == "horses" else 1], rng)
    # Bookcase and chest on the far right
    chest = float(np.clip(w - 2.55, 0.7, 0.95))
    bx, half = w - 0.14 - chest / 2, chest / 2
    with at(p, (bx, d, 0), scale=(chest / 0.95, 1, 1)):
        drawers(p, 0.95, 0.72, mat, wood, 3, 0.42, 1, open_=1)
        p.box((-0.475, -0.24, 0.72), (-0.45, 0, 1.55), mat, wood, skip="kb")
        p.box((0.45, -0.24, 0.72), (0.475, 0, 1.55), mat, wood, skip="kb")
        quad(p, -0.45, 0.72, 0.45, 1.55, mat, dim(wood, 0.5), -0.01)
        for zz in (1.13, 1.53):
            p.box((-0.45, -0.24, zz), (0.45, -0.01, zz + 0.022), mat, wood, skip="klr")
        with at(p, (0, -0.21, 1.152)):
            books(p, -0.42, 0.16, rng, 0.27)
            with at(p, (0.3, 0.08, 0), 20):
                p.box((-0.07, -0.05, 0), (0.07, 0.05, 0.1), "paint", srgb("#b03028"))
                ball(p, (0, 0, 0.14), 0.045, "paint", srgb("#c8a020"), 6, 4)
        with at(p, (0, -0.21, 0.74)):
            books(p, 0.12, 0.42, rng, 0.3)
        with at(p, (-0.18, -0.12, 1.552)):  # globe
            p.lathe([(0.07, 0), (0.06, 0.015), (0.012, 0.03), (0.012, 0.07)], "oak", 9)
            k, m = 12, 7
            u, v = np.meshgrid(np.arange(k), np.arange(m))
            land = np.sin(u * 1.3 + 1) * np.cos(v * 1.1) + 0.6 * np.sin(u * 2.9 + v)
            cells(p, lambda a, b: np.c_[0.125 * np.sin(b * math.pi) * np.cos(a * 2 * math.pi), 0.125 * np.sin(b * math.pi) * np.sin(a * 2 * math.pi), 0.2 - 0.125 * np.cos(b * math.pi)], k, m, "paint", lambda i, j: srgb("#9a8a4a") if land[j, i] > 0.35 else srgb("#2f5a80"))
    if c("tree", "small") == "small":
        c.xmas(bx - half * 0.42, d - 0.33, "small", 0.95, z=0.72)
    # Night table, lamp with stars cut in its shade
    gap = bx - half - 2.0
    if gap < 0.36:  # no room for the night table: the lamp stands on the bookcase
        with at(p, (bx + half * 0.5, d - 0.13, 1.552)):
            lamp_table(c.a, c.name, "white" if theme == "space" else "rose", 0.5, 0.32, c.lit("lamp"), "#ffc478")
    else:
        with at(p, (2.0 + min(gap, 0.6) / 2, d - 0.26, 0)):
            table(p, 0.42, 0.42, 0.52, mat, wood, shelf=True)
            with at(p, (0, 0, 0.52)):
                lamp_table(c.a, c.name, "white" if theme == "space" else "rose", 0.56, 0.32, c.lit("lamp"), "#ffc478")
                for i in range(3):
                    q = -1.57 + (i - 1) * 0.75
                    with at(p, (0.148 * math.cos(q), 0.148 * math.sin(q), 0.43), math.degrees(q) + 90, pitch=-16):
                        star(p, 0.028, "paper", srgb("#a8701c", "paper"))
            with at(p, (0.02, -0.12, 0.15)):
                books(p, -0.15, 0.1, rng, 0.2)
    # The floor: a railway in a ring, blocks, a drawing half done
    fx, fy = w * 0.6, max(1.75, d * 0.52)
    railway(p, fx, fy, 0.5)
    for i in range(6):
        with at(p, (fx - 0.78 + 0.13 * (i % 2) + 0.02 * i, fy + 0.25 - 0.14 * (i // 2), 0), 25 * i):
            p.box((-0.03, -0.03, 0), (0.03, 0.03, 0.06), "paint", srgb(("#b03028", "#2f5a9a", "#c8a020", "#2f7a4a")[i % 4]), skip="b")
    with at(p, (fx - 0.1, fy + 0.03, 0.004), 12):
        level(p, -0.13, -0.1, 0.13, 0.1, 0, "paper", (1, 0.97, 0.9, 0))
        for i in range(4):
            level(p, -0.1 + 0.02 * i, 0.05 - 0.035 * i, 0.06, 0.06 - 0.035 * i, 0.001, "paper", srgb("#b02020" if i < 1 else "#28407a", "paper"))
    with c.on("right", d * 0.16 + 0.38):
        door(p, ajar=30, dark=True)
    if theme == "space":  # a model aeroplane on a thread
        with at(p, (w * 0.62, d * 0.55, 1.92), 32, roll=14):
            p.tube([(0, -0.17, 0), (0, -0.1, 0.012), (0, 0.17, 0.008)], [0.012, 0.024, 0.008], "paint", 6, srgb("#8a8d92"))
            p.box((-0.23, -0.08, 0.0), (0.23, -0.01, 0.008), "paint", srgb("#8a8d92"))
            p.box((-0.08, 0.13, 0.006), (0.08, 0.17, 0.012), "paint", srgb("#a02820"))
            p.box((-0.004, 0.12, 0.01), (0.004, 0.17, 0.07), "paint", srgb("#a02820"))
        p.tube([(w * 0.62, d * 0.55, 1.93), (w * 0.62, d * 0.55, h)], 0.0012, "plastic", 3, caps=False)
    if c.lit("night"):
        with c.on("right", d * 0.62, 0.32):
            p.box((-0.03, -0.03, -0.04), (0.03, 0, 0.02), "trim", skip="k")
            star(p, 0.05, "lit", glow("#ffb050", 2.2), 0.04)
            c.a.lamp("figure", (0, -0.09, 0), 0.03, (1, 0.4, 0.1), 0.03, c.name)


def railway(p: Mesh, x: float, y: float, r: float, start: float = 4.1) -> None:
    """An oval of toy track; start: how far round its engine is, in radians."""
    k = max(28, round(r * 44))
    an = np.arange(k + 1) / k * 2 * math.pi
    for s in (-0.022, 0.022):
        p.tube(np.c_[x + (r + s) * np.cos(an), y + (r + s) * np.sin(an) * 0.8, np.full(k + 1, 0.012)], 0.004, "metal", 3, caps=False)
    for t in an[:-1]:
        with at(p, (x + r * math.cos(t), y + r * 0.8 * math.sin(t), 0), math.degrees(t)):
            level(p, -0.04, -0.012, 0.04, 0.012, 0.006, "walnut")
    for i, (hue, tall) in enumerate((("#1c1c20", 0.07), ("#a02820", 0.055), ("#2f6a4a", 0.055), ("#a02820", 0.065))):
        t = start - i * 0.17 / r
        with at(p, (x + r * math.cos(t), y + r * 0.8 * math.sin(t), 0.014), math.degrees(t)):
            p.box((-0.026, -0.065, 0.012), (0.026, 0.065, 0.012 + tall), "paint", srgb(hue), skip="b")
            for sx in (-1, 1):
                for sy in (-0.04, 0.04):
                    quadwheel(p, sx * 0.027, sy)
            if i == 0:
                p.lathe([(0.01, 0.08), (0.014, 0.12)], "paint", 6, (0, 0.035, 0), srgb("#1c1c20"))


def quadwheel(p: Mesh, x: float, y: float) -> None:
    pts = [(x, y + 0.013 * math.cos(t), 0.013 + 0.013 * math.sin(t)) for t in np.arange(6) / 6 * 6.283]
    p.poly(pts if x > 0 else pts[::-1], "metal", (0.2, 0.2, 0.2, 0))


def den(c: Room) -> None:
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("panel", "brown", ceiling=(0.4, 0.39, 0.36, 0))
    c.dress("drapes", "#8a6a44")
    # Hung ceiling: a grid of thin white rails, one tile stained by an old leak, one a little out of its place
    for i in range(1, int(w / 0.61) + 1):
        level_down(p, i * 0.61 - 0.012, 0, i * 0.61 + 0.012, d, h - 0.004, (0.55, 0.54, 0.5, 0))
    for j in range(1, int(d / 1.22) + 1):
        level_down(p, 0, j * 1.22 - 0.012, w, j * 1.22 + 0.012, h - 0.005, (0.55, 0.54, 0.5, 0))
    level_down(p, 1.24, 1.24, 1.8, 2.42, h - 0.002, (0.32, 0.27, 0.19, 0))
    on = c("tv", "tree") if c.lit("tv") else "off"
    cloth = c("sofa", "plaid")
    with at(p, (w * 0.33, d - 0.5, 0)):
        sofa(p, rng, cloth, 3, 2.1, c("sofa_style", "square"))
        cover(p, c.name, 0.45, 0.8, ("#2a2420", "#c89030", "#a85024", "#c8bca0", "#6a4a2a"))
        with at(p, (-0.62, 0, 0.45), -14, pitch=-14):
            pillow(p, 0.42, "cloth_plain", srgb("#a85024", "cloth_plain"))
    with at(p, (w * 0.33 - 1.32 if w * 0.33 > 1.6 else w * 0.33 + 1.34, d - 0.42, 0)):
        table(p, 0.45, 0.45, 0.55, "oak", (0.4, 0.3, 0.22, 0))
        with at(p, (0, 0, 0.55)):
            lamp_table(c.a, c.name, "wood", 0.68, 0.34, c.lit("lamp"), "#ffb860")
    # The big old set with its wooden case, angled out of the corner
    with at(p, (w - 1.12, d - 0.62, 0), -24):
        table(p, 0.95, 0.5, 0.42, "walnut", (0.7, 0.6, 0.5, 0), shelf=True)
        with at(p, (0, -0.22, 0.42)):
            television(c.a, c.name, 0.86, on, wood=True, much=0.3 if c.lit("lamp") else 0.42)
        with at(p, (-0.14, -0.17, 0.1655)):
            recorder(p)
        for i, (dx, tone) in enumerate(((0, "#24242a"), (0.006, "#c4b8a0"), (-0.004, "#8a2420"), (0.003, "#1c1c20"))):  # tapes lying beside it: they would not stand
            with at(p, (0.225 + dx, -0.09, 0.1655 + 0.0262 * i), 3 * math.sin(i * 2.4)):
                p.box((-0.095, -0.055, 0), (0.095, 0.055, 0.0256), "paper", srgb(tone, "paper"), skip="b")
                quad(p, -0.08, 0.005, 0.03, 0.021, "paper", srgb("#d8cfae", "paper"), -0.0556)
        with at(p, (-0.2, -0.06, 0.42 + 0.86 * 0.8)):
            for i, (dx, t) in enumerate(((0, "#1c1c20"), (0.012, "#2a4a7a"), (-0.01, "#1c1c20"))):
                with at(p, (dx, 0, 0.028 * i), 6 * i):
                    p.box((-0.095, -0.055, 0), (0.095, 0.055, 0.027), "plastic", srgb(t, "plastic"), skip="b")
        tk = c("tree", "small")
        if tk == "small":
            pass
    if c("tree", "small") == "small":
        with at(p, (w * 0.585, d - 0.3, 0)):
            put(p, borrow("stool"))
        c.xmas(w * 0.585, d - 0.3, "small", 1.25, z=0.44)
    elif c("tree") == "silver":
        c.xmas(w * 0.6, d - 0.55, "silver", 0.88, balls=26, minis=34)
    bags = {"bicycle": ((w * 0.86, d * 0.42, 0), (w * 0.66, d * 0.6, 0)), "untangle": ((w * 0.86, d * 0.36, 0), (w * 0.72, d * 0.58, 0))}.get(str(c("tale")), ((w * 0.4, d * 0.45, 0), (w * 0.6, d * 0.5, 0)))
    with at(p, bags[0], 28):
        beanbag(p, srgb("#8a1c20", "cloth_plain"), c.seed)
    with at(p, bags[1], -20):
        beanbag(p, srgb("#26406e", "cloth_plain"), c.seed + 1, 0.42)
    if c("console", True):
        with at(p, (w * 0.79, d * 0.55, 0), -24):  # a game left paused
            p.bevel_box((-0.13, -0.1, 0), (0.13, 0.1, 0.055), 0.008, "plastic", srgb("#8a8784", "plastic"))
            p.box((-0.06, -0.02, 0.055), (0.06, 0.05, 0.1), "plastic", srgb("#4a4a50", "plastic"), skip="b")
            quad(p, -0.1, 0.012, -0.03, 0.03, "plastic", srgb("#3a3a40", "plastic"), -0.101)
            quad(p, 0.08, 0.018, 0.09, 0.024, "lit", glow("#ff2010", 3), -0.102)
        put(p, borrow("gamepad"), (w * 0.68, d * 0.43, 0.004), 150, 1.0)
        put(p, borrow("gamepad"), (w * 0.85, d * 0.42, 0.004), 230, 1.0)
    with at(p, {"bicycle": (w * 0.56, d * 0.66, 0), "untangle": (w * 0.64, d * 0.42, 0)}.get(str(c("tale")), (w * 0.5, d * 0.41, 0))):  # popcorn, some of it on the carpet
        p.lathe([(0.066, 0), (0.07, 0.004), (0.122, 0.05), (0.146, 0.106), (0.148, 0.112), (0.143, 0.113), (0.136, 0.098), (0.11, 0.05)], "plastic", 20, tint=srgb("#a83028", "plastic"))
        for i in range(46):
            q, r = i * 2.4, 0.0176 * math.sqrt(i)
            ball(p, (r * math.cos(q), r * math.sin(q), 0.112 - r * 0.16 + 0.011 * (i * 5 % 4)), 0.0118, "trim", dim(srgb("#f4ead0", "trim"), 1.05 - 0.1 * (i % 2)), 5, 3)
        for i in range(7):
            ball(p, (float(rng.uniform(-0.32, 0.32)), float(rng.uniform(-0.3, -0.14)), 0.01), 0.013, "trim", srgb("#e0d4a8", "trim"), 4, 2)
    for i in range(5):  # tapes out of their sleeves
        with at(p, (w * 0.93 - 0.1 * i, d * 0.52 + 0.06 * (i % 2), 0), 37 * i):
            p.box((-0.095, -0.052, 0), (0.095, 0.052, 0.025), "plastic", srgb("#17171a" if i % 2 else "#c4b8a0", "plastic"), skip="b")
            level(p, -0.06, -0.03, 0.06, 0.025, 0.0255, "paper", (0.95, 0.92, 0.82, 0))
    # Bookcase of tapes on the right wall, darts and pictures elsewhere
    with c.on("right", d * 0.4):
        for x in (-0.45, 0.45):
            p.box((x - 0.012, -0.24, 0), (x + 0.012, 0, 1.85), "walnut", (0.6, 0.5, 0.4, 0), skip="kb")
        for j, z in enumerate((0.08, 0.5, 0.92, 1.34, 1.83)):
            p.box((-0.45, -0.24, z), (0.45, 0, z + 0.022), "walnut", (0.6, 0.5, 0.4, 0), skip="klr")
            if j < 4:
                with at(p, (0, -0.2, z + 0.022)):
                    books(p, -0.43, 0.42 - 0.2 * (j % 2), rng, 0.3, tapes=j in (1, 2))
        put(p, borrow("boombox"), (0, -0.13, 1.852), 6, 0.6)
        c.a.sound("music", (0, -0.13, 2.0))
    with c.on("back", w * 0.23, 1.5):
        picture(p, 0.4, 0.3, "landscape", rng, "oak", border=0.03)
    with c.on("back", w * 0.44, 1.52):
        picture(p, 0.3, 0.4, "family", rng, "oak", border=0.03)
    with c.on("left", d * 0.55, 1.5):
        k = 20
        with at(p, (0, -0.03, 0), pitch=90):
            v = [(r * math.cos(t), r * math.sin(t), 0.0) for r in (0.225, 0.17, 0.155, 0.1, 0.085, 0.012) for t in np.arange(k) / k * 6.283]
            faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(5) for i in range(k)]
            tone = [srgb("#141414") if f < k else srgb(("#a02820", "#2f6a3a")[f % 2]) if f // k in (1, 3) else srgb(("#141414", "#c8b890")[f % 2]) for f in range(len(faces))]
            patch(p, np.array(v), faces, "paint", tone, smooth=False)
            disc(p, (0, 0, 0.001), 0.014, "paint", srgb("#a02820"), 8)
        for a, b in ((0.05, 0.09), (-0.03, 0.02), (0.1, -0.06)):
            p.tube([(a, -0.03, b), (a + 0.005, -0.15, b - 0.012)], [0.002, 0.004], "metal", 4, srgb("#a8843c", "metal"))
            quad(p, a - 0.012, b - 0.03, a + 0.022, b + 0.004, "paint", srgb("#a02820"), -0.16)
    n = 15  # big old bulbs along the top of the panelling
    for i in range(n):
        x = (i + 0.5) / n * w
        c.a.bulb("c7", ("red", "green", "amber", "blue", "orange")[i % 5], (x, d - 0.03, h - 0.07 - 0.035 * abs(math.sin(i * 1.05))), (0, -0.4, -1), string=62)
    p.tube([(i / 24 * w, d - 0.025, h - 0.06 - 0.035 * abs(math.sin(i * 0.65))) for i in range(25)], 0.003, "rubber", 3, (0.3, 0.5, 0.3, 0), caps=False)


def level_down(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, tint: Tint) -> None:
    p.poly([(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)], "trim", tint)


def coat(p: Mesh, tint: Tint, long: float, rng: np.random.Generator, wide: float = 0.34, fine: bool = True) -> None:
    """On a hook at the origin, against a wall at y 0: hung by its collar, so that the shoulders slope and the cloth falls into folds toward its hem; buttons, pockets, sleeves that keep the bend of an elbow.
    fine: False for one of many in a heap."""
    n, half = 16 if fine else 10, wide / 2
    u = np.linspace(0, 1, n + 1)
    vs = np.array([0, 0.03, 0.3, 0.6, 0.82, 0.93, 1.0] if fine else [0, 0.35, 0.8, 0.93, 1.0])
    seed = float(np.sum(tint[:3])) * 40 + long * 9
    sheet, ink = [], []
    fold = np.sin(u * 17 + 2) + 0.7 * np.sin(u * 31 + seed)
    front = np.where(u > 0.53, -0.012, 0.0)  # one side buttons over the other
    for v in vs:
        w = half * np.interp(v, [0, 0.7, 0.92, 1], [1.08, 0.95, 0.8, 0.22])
        bulge = (0.05 + 0.1 * np.sin(u * math.pi)) * np.interp(v, [0, 0.85, 1], [1, 0.9, 0.35])
        sheet.append(np.c_[(u * 2 - 1) * w + 0.006 * np.sin(seed + v * 5), -bulge - 0.017 * fold * (1 - v) ** 0.8 * np.sin(u * math.pi) ** 0.3 + front * (v < 0.95), np.full(n + 1, -long * (1 - v)) + 0.008 * np.sin(u * 9 + seed) * (1 - v)])
        k = (0.93 - 0.13 * fold * (1 - v * 0.7)) * (0.7 if v == 0 else 1.0) * np.where(np.abs(u - 0.5) < 0.02, 0.6, 1)
        ink.append(np.c_[np.outer(k, tint[:3]), np.zeros(n + 1)])
    m = n + 1
    p.add(np.vstack(sheet), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(vs) - 1) for i in range(n)], "cloth_plain", np.clip(np.vstack(ink), 0, 1), smooth=True)
    if not fine:  # on a rail one sees round them: their backs
        p.add(np.vstack(sheet), [(j * m + n, j * m, (j + 1) * m, (j + 1) * m + n) for j in range(len(vs) - 1)], "cloth_plain", dim(tint, 0.8))
    for s in (-1, 1):
        pts = [(s * wide * 0.17, -0.056, -0.035), (s * wide * 0.36, -0.06, -0.085), (s * wide * 0.47, -0.066, -0.17), (s * wide * 0.555, -0.07, -0.32), (s * wide * 0.565, -0.082, -0.45), (s * wide * 0.55, -0.095, -0.6)]
        long_ = max(1.0, 0.6 / max(long * 0.8, 0.3))  # a short jacket has short sleeves
        pts = [(x, y, z / long_) for x, y, z in pts]
        p.tube(pts, [0.024, 0.05, 0.054, 0.052, 0.05, 0.046], "cloth_plain", 8 if fine else 6, dim(tint, 0.94), caps=False)
        x, y, z = pts[-1]
        p.lathe([(0.0005, 0.012), (0.044, 0.01), (0.049, 0.0), (0.05, 0.05), (0.046, 0.053)] if fine else [(0.0005, 0.01), (0.049, 0.0)], "cloth_plain", 8 if fine else 6, (x, y, z), dim(tint, 0.8))
        if long > 0.6 and fine:  # flap of a pocket
            q = np.array([(s * half * 0.35, 0), (s * half * 0.8, 0.012)])
            zz = -long * 0.62
            face = lambda x_, z_: (x_, -(0.05 + 0.1 * math.cos(x_ / half * math.pi / 2)) - 0.03, z_)
            f = [face(q[0, 0], zz), face(q[1, 0], zz + 0.012), face(q[1, 0], zz + 0.062), face(q[0, 0], zz + 0.05)]
            p.poly(f[::s], "cloth_plain", dim(tint, 0.78))
    for i in range(3 if fine else 0):
        z = -long * (0.2 + 0.19 * i)
        p.poly([(0.018 + 0.011 * math.cos(q), -0.172 + 0.035 * (i == 0), z + 0.011 * math.sin(q)) for q in np.arange(6) * math.pi / 3], "plastic", (0.06, 0.05, 0.045, 0))
    # Its collar: a thick roll round the hook, open in front, the lining dark within.
    if fine:
        puff(p, (-0.075, -0.075, -0.07), (0.075, -0.012, 0.005), 0.028, "wool", dim(tint, 1.25), 0.004, skip="k")
    for s in (-1, 1):
        f = [(s * 0.012, -0.1, -0.13), (s * 0.095, -0.098, -0.1), (s * 0.085, -0.08, -0.02), (s * 0.03, -0.085, -0.012)]
        p.poly(f[::s], "cloth_plain", dim(tint, 1.12))


def hall(c: Room) -> None:
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("damask", "wood")
    c.dress("none", "#c8bca4")
    # Stairs go up away from the window along the right wall to a landing, and turn out of sight.
    wide, n, rise, run = min(1.0, w * 0.38), 8, min(0.187, (h - 1.0) / 8), 0.25
    x0, y0 = w - wide, max(1.15, d - 0.85 - 8 * 0.25)
    white: Tint = (0.5, 0.49, 0.46, 0)
    for i in range(n):
        y, z = y0 + i * run, i * rise
        quad(p, x0, z, w, z + rise - 0.03, "trim", white, y)
        p.box((x0 - 0.02, y - 0.025, z + rise - 0.03), (w, y + run, z + rise), "oak", (0.4, 0.32, 0.26, 0), skip="bkr")
        p.poly([(x0, y + run, 0), (x0, y, 0), (x0, y, z + rise - 0.03), (x0, y + run, z + rise - 0.03)], "trim", white)
        level(p, x0 + 0.16, y - 0.026, w - 0.16, y + run, z + rise + 0.004, "carpet", (0.36, 0.09, 0.09, 0))
        quad(p, x0 + 0.16, z, w - 0.16, z + rise - 0.0, "carpet", (0.33, 0.08, 0.08, 0), y - 0.028)
    lz, ly = n * rise, y0 + n * run
    level(p, x0, ly - 0.02, w, d, lz, "oak", (0.4, 0.32, 0.26, 0))
    p.poly([(x0, d, 0), (x0, ly, 0), (x0, ly, lz), (x0, d, lz)], "trim", white)
    with c.on("back", w - wide / 2, lz + 0.02), at(p, (0, 0, 0.35)):
        wreath(c.a, rng, 0.19, "multi")
    for i in range(3):  # everyone, climbing with the stairs
        with c.on("right", y0 + 0.35 + 0.62 * i, 1.62 + 0.46 * i):
            if 1.9 + 0.46 * i < h:
                picture(p, 0.3, 0.38, "family", rng, "walnut", border=0.03)
    # Banister
    top = 0.88
    def rail(t: float) -> tuple[float, float, float]:
        return (x0 + 0.05, y0 + 0.02 + t * n * run, rise + top + t * (n - 1) * rise + 0.02)
    p.tube([rail(0), rail(0.5), rail(1), (x0 + 0.05, d - 0.03, lz + top)], 0.03, "walnut", 6, (0.7, 0.6, 0.5, 0), caps=False)
    for i in range(n * 2):
        y, z = y0 + (i + 0.5) * run / 2, (i // 2 + 1) * rise
        t = (y - y0 - 0.02) / (n * run)
        p.tube([(x0 + 0.05, y, z), (x0 + 0.05, y, rail(t)[2] - 0.02)], [0.014, 0.011], "trim", 4, white, caps=False)
    with at(p, (x0 + 0.05, y0 - 0.06, 0)):
        p.box((-0.05, -0.05, 0), (0.05, 0.05, 1.12), "trim", white, skip="b")
        p.bevel_box((-0.065, -0.065, 1.12), (0.065, 0.065, 1.16), 0.01, "walnut", (0.7, 0.6, 0.5, 0))
        ball(p, (0, 0, 1.21), 0.055, "walnut", (0.7, 0.6, 0.5, 0), 9, 5)
    # The garland winds round the rail; it is seen from the hall's side, x smaller
    pts = [np.array(rail(t)) + (-0.03, 0, -0.02 - 0.12 * abs(math.sin(t * 4 * math.pi))) for t in np.linspace(0, 1, 25)]
    garland(c.a, rng, pts, c("lights", "warm"), every=0.09, thick=0.075, bows=(0.0, 0.25, 0.5, 0.75, 1.0), step=0.055)
    # Coats on the left wall, hats above, boots under them in their puddles
    k = int(c("coats", 5))
    dyes = ("#8a1c20", "#24406e", "#3a4a34", "#6a5a44", "#b0702a", "#4a2a4a")
    cy = d * 0.42
    with c.on("left", cy, 1.62):
        long = 0.3 * k + 0.1
        p.box((-long / 2, -0.03, -0.05), (long / 2, 0, 0.05), "oak", (0.42, 0.34, 0.28, 0), skip="k")
        p.box((-long / 2, -0.2, 0.17), (long / 2, 0, 0.19), "oak", (0.42, 0.34, 0.28, 0), skip="k")
        for i in range(k):
            x = -long / 2 + 0.2 + 0.3 * i
            p.tube([(x, -0.02, 0), (x, -0.09, -0.01), (x, -0.1, 0.03)], 0.007, "chrome", 4, srgb("#a87c34", "chrome"), caps=False)
            with at(p, (x, -0.03, -0.01)):
                coat(p, srgb(dyes[i % 6], "cloth_plain"), (1.0, 0.86, 0.62, 0.95, 0.55, 0.8)[i % 6], rng, 0.34 if i % 3 < 2 else 0.27)
        for i, (x, t) in enumerate(((-long * 0.3, "#8a1c20"), (0.02, "#c8bca0"), (long * 0.32, "#1e4a30"))):
            with at(p, (x, -0.11, 0.19), 20 * i):
                p.lathe([(0.09, 0), (0.095, 0.035), (0.085, 0.045), (0.07, 0.1), (0.03, 0.125)], "wool", 9, tint=srgb(t, "wool"))
                ball(p, (0, 0, 0.14), 0.03, "wool", (0.9, 0.87, 0.8, 0), 6, 3)
        cells(p, lambda u, v: np.c_[long / 2 - 0.22 + 0.13 * u + 0.02 * np.sin(v * 6), -0.17 - 0.02 * np.sin(u * 3), -0.75 * (1 - v)], 2, 10, "wool", lambda i, j: srgb("#a81e1e" if (j // 2) % 2 else "#d8cdb0", "wool"))
    with at(p, (0.32, cy, 0)):
        p.box((-0.24, -0.85, 0), (0.26, 0.8, 0.012), "rubber", (0.7, 0.6, 0.5, 0), skip="b")
        for i, (dye, s) in enumerate((("", 1.0), ("#8a1c20", 0.72), ("#3a3028", 0.95), ("#24406e", 0.6))):
            y = -0.6 + 0.38 * i
            for q in (-1, 1):
                fallen = i == 1 and q == 1
                with at(p, (-0.02 + 0.03 * (q > 0), y + q * 0.065, 0.012 + 0.05 * fallen), 90 + float(rng.uniform(-14, 14)), roll=82 if fallen else 0, scale=s):
                    boot(p, srgb(dye or "#2f4a34", "plastic"))
            disc(p, (0.03, y, 0.0135), 0.12 * s + 0.03, "glass_dark", (1, 0.9, 0.8, 0), 9)
    # Back: a door to the lit kitchen, ajar
    dx = (w - wide) * 0.5
    with c.on("back", dx):
        door(p, ajar=0)
        with at(p, (0, -0.01, 1.42)):
            wreath(c.a, rng, 0.17, "")
    # The table with the lamp, keys, a parcel that came late
    with at(p, (0.3, d - 0.62, 0), 90):
        table(p, 0.72, 0.34, 0.76, "walnut", (0.75, 0.65, 0.55, 0), legs="turned")
        with at(p, (0.05, 0, 0.76)):
            lamp_table(c.a, c.name, "brass", 0.6, 0.35, c.lit("table"))
        with at(p, (-0.24, -0.02, 0.76), 14):
            p.box((-0.09, -0.07, 0), (0.09, 0.07, 0.09), "paper", srgb("#a88454", "paper"), skip="b")
            for s in (-1, 1):
                p.box((s * 0.04 - 0.002, -0.0715, 0), (s * 0.04 + 0.002, 0.0715, 0.0915), "paper", (0.9, 0.86, 0.74, 0), skip="b")
        with at(p, (0.27, -0.08, 0.761)):
            for i in range(3):
                p.box((-0.03 + 0.014 * i, -0.02 + 0.01 * i, 0), (-0.022 + 0.014 * i, 0.03, 0.004), "chrome", skip="b")
    with c.on("left", d - 0.62, 1.62):
        put(p, borrow("mirror"), (0, -0.02, -0.38), scale=0.95)
    # A sledge against the far wall by the door, still wet, and one mitten on the floor
    with at(p, (min(dx + 0.68, x0 - 0.2), d - 0.24, 0), -6, pitch=-9, scale=0.84):
        for i in range(4):
            p.box((-0.17 + 0.09 * i, 0, 0.05), (-0.095 + 0.09 * i, 0.015, 1.0), "oak", (0.5, 0.36, 0.24, 0))
        for z in (0.2, 0.8):
            p.box((-0.2, 0.015, z), (0.22, 0.04, z + 0.05), "paint", srgb("#8a1c20"))
        for s in (-1, 1):
            p.tube([(0.01 + s * 0.2, 0.07, 0.0), (0.01 + s * 0.2, 0.08, 0.9), (0.01 + s * 0.17, 0.02, 1.08)], 0.009, "metal", 5, srgb("#8a1c20", "metal"), caps=False)
    with at(p, (w * 0.42, y0 - 0.25, 0), 35):
        puff(p, (-0.045, -0.08, 0), (0.045, 0.06, 0.035), 0.017, "wool", srgb("#a81e1e", "wool"), 0.004, skip="b")
        puff(p, (0.04, -0.04, 0), (0.075, 0.03, 0.028), 0.013, "wool", srgb("#a81e1e", "wool"), skip="b")
        puff(p, (-0.05, 0.055, 0), (0.05, 0.1, 0.04), 0.015, "wool", (0.9, 0.87, 0.8, 0), skip="b")
    rug(p, w * 0.33 + 0.1, y0 - 0.35, 0.62, 0.4, ("#2a4468", CREAM, RED, CREAM))
    if c.lit("ceiling"):
        with at(p, (dx + 0.1, d * 0.42, h)):
            dome(p, [(0.0005, -0.172), (0.055, -0.166), (0.105, -0.142), (0.145, -0.1), (0.16, -0.055), (0.15, -0.03), (0.12, -0.02)], (0.05, 0, -0.08), "#ffcf94", 2.5, 18, inside=False)
            p.lathe([(0.06, -0.025), (0.13, -0.02), (0.13, 0.0)], "chrome", 12, tint=srgb("#a87c34", "chrome"))
            c.a.lamp("ceiling", (0, 0, -0.21), 0.26, room=c.name, size=0.08)
    c.a.sound("clock", (0.3, d - 0.4, 1.4))
    c.a.sound("creak", (w - 0.4, d * 0.6, 0.9))


def boot(p: Mesh, t: Tint) -> None:
    """A winter boot: rubber foot with a welt and a heel, a shaft that leans, fleece at the top."""
    sole = [(0.036, -0.02), (0.038, 0.068), (0.025, 0.096), (0.0, 0.101), (-0.025, 0.096), (-0.038, 0.068), (-0.036, -0.02), (-0.045, -0.085), (-0.034, -0.136), (0.0, -0.158), (0.034, -0.136), (0.045, -0.085)]
    n = 22  # drawn round without corners
    k_ = np.array([*sole, *sole[:3]])
    t_ = np.linspace(0, 12, n, endpoint=False)
    i_, f_ = t_.astype(int), (t_ % 1)[:, None]
    p0, p1, p2, p3 = (k_[(i_ + e) % 12] for e in (-1, 0, 1, 2))
    sole = 0.5 * (2 * p1 + (p2 - p0) * f_ + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f_**2 + (3 * p1 - p0 - 3 * p2 + p3) * f_**3)
    v = np.array([(x * k, y * k + 0.002, z) for z, k in ((0.0, 1.0), (0.022, 1.04)) for x, y in sole])
    p.add(v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "rubber", PLAIN, smooth=True)
    p.poly(v[n:], "rubber")
    # Upper, from the sole to the ankle in four steps, then the shaft
    rows = []
    for z, wide, y0, y1 in ((0.02, 1.0, -0.156, 0.098), (0.045, 0.99, -0.154, 0.1), (0.066, 0.95, -0.14, 0.099), (0.085, 0.87, -0.112, 0.098), (0.103, 0.88, -0.07, 0.095), (0.125, 0.92, -0.034, 0.094), (0.19, 0.98, -0.012, 0.1), (0.3, 1.1, -0.014, 0.106)):
        a = np.arange(n) / n * 2 * math.pi
        ring = np.c_[0.046 * wide * np.cos(a), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(a)]
        k = float(np.interp(z, [0.02, 0.055, 0.085, 0.12], [1, 0.85, 0.35, 0]))  # low down it is as wide as its sole
        ring = ring * (1 - k) + np.array(sole) * 0.985 * k
        rows.append(np.c_[ring, np.full(n, z) + (0.012 * np.sin(a) if z > 0.25 else 0)])
    m = n
    tone = np.repeat((0.8, 0.95, 1.02, 1.05, 0.95, 0.92, 1.0, 1.05), m)
    p.add(np.vstack(rows), [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(7) for i in range(m)], "plastic", np.c_[np.clip(np.outer(tone, t[:3]), 0, 1), np.zeros(8 * m)], smooth=True)
    p.lathe([(0.056, 0.285), (0.064, 0.295), (0.062, 0.312), (0.05, 0.312), (0.046, 0.29)], "wool", 18, (0, 0.046, 0), (0.8, 0.77, 0.7, 0))
    disc(p, (0, 0.046, 0.288), 0.05, "wool", (0.12, 0.1, 0.09, 0), 18)


WEAVE = {"curtain": 6.0, "cloth_plain": 4.0, "wool": 2.0, "wallpaper": 1.6}
"""How much finer than the palette has it: its knit is meant for scarves, and would make curtains of rope."""

import clutter
import tales

BUILD = {"living": living, "kitchen": kitchen, "dining": dining, "bedroom": bedroom, "kidsroom": kidsroom, "den": den, "hall": hall, **tales.ROOMS}


def furnish(a: Asset, kind: str, w: float, d: float, h: float, seed: int = 0, **options: Any) -> dict[str, Any]:
    if kind not in BUILD:
        raise ValueError(f"no room of kind {kind}: {', '.join(KINDS)}")
    if wrong := set(options) - OPTIONS[""] - OPTIONS[kind]:
        raise ValueError(f"{kind} takes no {', '.join(sorted(wrong))}; it takes {', '.join(sorted(OPTIONS[''] | OPTIONS[kind]))}")
    o = {"name": kind, **options}
    cx, ww, wh, sill = o.get("window") or (w / 2, 2.4, 1.45, 0.55)
    p, before = a.near, a.near.triangles
    for m in (a.near, a.far):
        m.__dict__["house"] = a.name.split("_")[0]  # whose photographs hang here (pictures.choose), and whose parlour one sees past a curtain (sills.slice_of)
    a.rooms.append({"name": o["name"], "kind": kind, "window": [[round(float(v), 3) for v in p.world((cx, 0, sill + wh / 2))], ww, wh, sill]})
    mirror = bool(o.get("mirror"))
    o["window"] = (w - cx if mirror else cx, ww, wh, sill)
    lit = len(a.bulbs)
    p.push((w, 0, 0) if mirror else (0, 0, 0), scale=(-1, 1, 1) if mirror else 1)
    try:
        first = len(p.faces)
        made = Room(a, w, d, h, seed, o)
        BUILD[kind](made)
        if o.get("tale"):
            tales.TALES[o["tale"]](made)
        grained(p, first)
        for i in range(first, len(p.faces)):
            if k := WEAVE.get(p.mats[i]):
                p.uvs[i] = p.uvs[i] * k
        for b in a.bulbs[lit:]:  # every room's strings are its own
            b["string"] += 100 * len(a.rooms)
    finally:
        p.pop()
    return {"name": o["name"], "triangles": p.triangles - before}


def furnish_preset(a: Asset, preset: str, w: float, d: float, h: float, **changes: Any) -> dict[str, Any]:
    o = {k: v for k, v in PRESETS[preset].items() if k != "size"} | changes
    return furnish(a, o.pop("kind"), w, d, h, o.pop("seed"), **o)


__all__ = ["GREEN", "KINDS", "OPTIONS", "PLAIN", "PRESETS", "WHITE", "cloth_of", "furnish", "furnish_preset"]
