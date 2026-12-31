"""Pictures for walls, shelves and tables, of three kinds: `prints` (paintings, old prints, posters, needlework, crayon), `snaps` (family photographs, behind glass), `wares` (what is printed to be sold or
read), and the frames they hang in. Each kind lies on several sheets, which are materials of their own (snaps, snaps2 ...): a picture's Cell knows its sheet, so ask by kind and name alone.
Every face in `snaps` is smeared on purpose, the dogs' and the cat's alone are not. Made by out/v3/prints/src and out/v4/pictures/src; what each is and where it comes from: CREDITS below and the LOG.md there;
all of them with their names: out/v4/pictures/index.jpg. Whose photographs are whose: ALBUMS by house, PEOPLE by person and age.

    framed(p, "prints", "ship", 0.74, 0.5, "oak")            # at y 0, middle at the origin, facing -y; w and h over the frame
    framed(p, "snaps", "wedding", 0.13, 0.17, "metal", GOLD, 0.012, stand=True)      # on z 0, leaning back on its strut
    hang(p, "snaps", "dog", 0.1, 0.125)                       # the picture alone
    hang(p, "wares", "book07", 0.03, 0.22)                    # the back of a book: thirty-two of them, SPINES
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from kit import PLAIN, Mesh, Tint, srgb


class Cell(NamedTuple):
    row: float
    column: float
    aspect: float
    """True width by height: in the sheet every picture is stretched to fill its cell."""
    look: float = 0.5
    """Where to hold on when it is cut to a frame of another shape: 0 its upper edge, 1 its lower."""
    size: float = 1.0
    """Of its rectangle, in quarters of the sheet: 2 the front of a carton, 1 a large one, 0.5 a small portrait (row and column then go in halves), 0.125 the back of a book."""
    sheet: str = ""
    """The material it lies on; empty: called as its kind is."""
    high: float = 0.0
    """How high its rectangle is where it is not a square."""


PRINTS = {
    "snow": Cell(0, 0, 1.40), "bridge": Cell(0, 1, 1.32), "ship": Cell(0, 2, 1.52), "ducks": Cell(0, 3, 1.57),
    "fruit": Cell(1, 0, 1.35), "flowers": Cell(1, 1, 0.74), "barn": Cell(1, 2, 1.69), "lighthouse": Cell(1, 3, 1.31),
    "sampler": Cell(2, 0, 0.70), "botanical": Cell(2, 1, 0.68), "map": Cell(2, 2, 1.20), "angel": Cell(2, 3, 0.69, 0.3),
    "card": Cell(3, 0, 1.59), "crayon_house": Cell(3, 1, 1.29), "crayon_tree": Cell(3, 2, 0.77), "autumn": Cell(3, 3, 1.57),
}
SNAPS = {
    # The ranch house
    "wedding": Cell(0, 0, 0.8, 0.25), "nurse": Cell(0, 1, 0.8, 0.25), "four": Cell(0, 2, 1.4, 0.35), "camp": Cell(0, 3, 1.4),
    "cake": Cell(1, 0, 1.4), "baby": Cell(1, 1, 1.0), "dog": Cell(1, 2, 1.0),
    # The grandmother: young, black and white; their children in the sixties; everybody on the steps
    "old_wedding": Cell(1, 3, 0.8, 0.25), "soldier": Cell(2, 0, 0.8, 0.25), "sixties": Cell(2, 1, 1.0), "beach": Cell(2, 2, 1.4), "porch": Cell(2, 3, 1.4, 0.4),
    # School portraits, small. The girl of the ranch house, four years running
    "girl5": Cell(3, 0, 0.8, 0.3, 0.5), "girl6": Cell(3, 0.5, 0.8, 0.3, 0.5), "girl7": Cell(3, 1, 0.8, 0.3, 0.5), "girl8": Cell(3, 1.5, 0.8, 0.3, 0.5),
    # The grandmother's grandchildren, four of them, three times each
    "anna6": Cell(3, 2, 0.8, 0.3, 0.5), "anna10": Cell(3, 2.5, 0.8, 0.3, 0.5), "anna17": Cell(3, 3, 0.8, 0.3, 0.5), "mark7": Cell(3, 3.5, 0.8, 0.3, 0.5),
    "mark10": Cell(3.5, 0, 0.8, 0.3, 0.5), "mark14": Cell(3.5, 0.5, 0.8, 0.3, 0.5), "susan5": Cell(3.5, 1, 0.8, 0.3, 0.5), "susan8": Cell(3.5, 1.5, 0.8, 0.3, 0.5),
    "susan12": Cell(3.5, 2, 0.8, 0.3, 0.5), "david6": Cell(3.5, 2.5, 0.8, 0.3, 0.5), "david9": Cell(3.5, 3, 0.8, 0.3, 0.5), "david13": Cell(3.5, 3.5, 0.8, 0.3, 0.5),
}

def laid(sheet: str, large: dict[str, float], small: dict[str, float], strip: dict[str, float] | None = None, look: float = 0.5) -> dict[str, Cell]:
    """Cells of one sheet, in order: the backs of books along its top, thirty-two; then whole quarters from the upper left; then small ones, a half by a half, in what is left. The numbers are true width by height."""
    out = {name: Cell(0, i / 8, a, 0.5, 0.125, sheet, 0.5) for i, (name, a) in enumerate((strip or {}).items())}
    free = [(r / 2, c / 2) for r in range(1 if strip else 0, 8) for c in range(8)]
    for size, names in ((1.0, large), (0.5, small)):
        for name, a in names.items():
            takes = {q: {(q[0] + i / 2, q[1] + k / 2) for i in range(round(2 * size)) for k in range(round(2 * size))} for q in free if size < 1 or q[0] % 1 == q[1] % 1 == 0}
            r, c = next(q for q, its in takes.items() if its <= set(free))
            free = [q for q in free if q not in takes[r, c]]
            out[name] = Cell(r, c, a, look if a < 1 else 0.45, size, sheet)
    return out


UP, WIDE = 0.8, 1.333
"""How photographs are cut. An instant print has its white rim in the picture: hang it as it is, 0.088 by 0.107 m."""
SNAPS2 = laid("snaps2", {
    # The grandmother's own people, black and white: her parents and five children before the farm; three sisters on a step; the whole school; two brothers on a running board; young people by a lake; women from the
    # works at noon; a young couple and a new house on a bare lot; horses and hay
    "farm": WIDE, "sisters": WIDE, "schoolhouse": WIDE, "runningboard": WIDE, "lake": WIDE, "workers": WIDE, "newhouse": WIDE, "hay": WIDE,
    # In a long gown, 1925; with a doll; her mother; her brother in uniform
    "christening": UP, "doll": UP, "greatgran": UP, "brother": UP,
}, {
    "greatgrandpa": UP, "confirmation": UP, "young": UP, "fair": UP,
    # Her three children at school, and as babies; the cat
    "robert7": UP, "robert12": UP, "robert17": UP, "james7": UP, "james11": UP, "carol6": UP, "carol11": UP, "carol17": UP, "baby_robert": UP, "baby_james": UP, "baby_carol": UP, "cat": UP,
}, look=0.3)
SNAPS3 = laid("snaps3", {
    # Colour, fifties to seventies: a tree with tinsel; the new car; her beans; a cart made of crates; a turkey; three homemade ghosts; a canyon; sleds
    "tinsel": WIDE, "sedan": WIDE, "garden": WIDE, "gocart": WIDE, "thanksgiving": WIDE, "halloween": WIDE, "canyon": WIDE, "sled": WIDE,
    "wedding70s": UP, "graduation": UP, "workshop": UP, "newborn": UP,
}, {
    "fish": UP, "prom": UP, "birthday": UP, "bridesmaids": UP,
    "anna4": UP, "anna8": UP, "anna13": UP, "anna15": UP, "mark5": UP, "mark8": UP, "mark12": UP, "mark17": UP, "baby_anna": UP, "baby_mark": UP, "baby_susan": UP, "baby_david": UP,
}, look=0.3)
SNAPS4 = laid("snaps4", {
    # Her grandchildren, eighties and nineties: a sprinkler; her silver wedding; a jigsaw; pumpkins; everybody at long tables; dough; presents; a boy and his grandfather on a dock
    "sprinkler": WIDE, "silver": WIDE, "jigsaw": WIDE, "pumpkins": WIDE, "reunion": WIDE, "dough": WIDE, "presents": WIDE, "dock": WIDE,
    "band": UP, "soccer": UP, "baseball": UP, "greatgrandchild": UP,
}, {
    "armchair": UP, "firstcar": UP, "seventy": UP, "college": UP,
    "susan4": UP, "susan10": UP, "susan15": UP, "susan17": UP, "david4": UP, "david11": UP, "david15": UP, "david17": UP,
    # Instant prints with their rims: the girl of the ranch house with the camcorder; the two of `blue`; the `couple`; ten at the table of `dinner`
    "instant_girl": 0.82, "instant_blue": 0.82, "instant_couple": 0.82, "instant_dinner": 0.82,
}, look=0.3)
SNAPS5 = laid("snaps5", {
    "ladder_snowman": WIDE, "ladder_newborn": WIDE, "ladder_shoulders": UP, "ladder_bike": UP, "ski": WIDE, "matching": WIDE, "church": UP, "firstdance": UP, "golden": WIDE, "threegen": WIDE, "class53": WIDE, "class74": WIDE,
}, {
    "class61": WIDE, "class68": WIDE, "class82": WIDE, "class90": WIDE, "sailing": WIDE, "moving": WIDE, "kids_row": WIDE, "friends": WIDE,
    "gala": UP, "daughter": UP, "pier": UP, "zoo": UP, "bicycle": UP, "bluecoat": UP, "railway": UP, "lawnsanta": UP,
}, look=0.3)
SNAPS6 = {  # the signalman's: the tower he kept; she at the ovens; their boy on the stool; the lid of a train set's carton
    "tower": Cell(0, 0, UP, 0.5, 2.0, "snaps6"), "bakery": Cell(0, 2, UP, 0.3, 2.0, "snaps6"), "boy_stool": Cell(2, 0, WIDE, 0.45, 2.0, "snaps6"), "box_train": Cell(2, 2, 1.5, 0.45, 2.0, "snaps6"),
}
SNAPS |= SNAPS2 | SNAPS3 | SNAPS4 | SNAPS5 | SNAPS6
PEOPLE = {
    "anna": ("baby_anna", "anna4", "anna6", "anna8", "anna10", "anna13", "anna15", "anna17"), "mark": ("baby_mark", "mark5", "mark7", "mark8", "mark10", "mark12", "mark14", "mark17"),
    "susan": ("baby_susan", "susan4", "susan5", "susan8", "susan10", "susan12", "susan15", "susan17"), "david": ("baby_david", "david4", "david6", "david9", "david11", "david13", "david15", "david17"),
    "robert": ("baby_robert", "robert7", "robert12", "robert17"), "james": ("baby_james", "james7", "james11"), "carol": ("baby_carol", "carol6", "carol11", "carol17"),
    "girl": ("girl5", "girl6", "girl7", "girl8"),
}
"""By age: the grandmother's four grandchildren, her three children, the girl of the ranch house. The number is how old."""
SNAPS_LADDER = ["wedding", "nurse", "four", "camp", "cake", "baby", "dog", "girl5", "girl6", "girl7", "girl8", "ladder_snowman", "ladder_newborn", "ladder_shoulders", "ladder_bike", "instant_girl"]
"""The ranch house's own."""
SNAPS_GRAN = ["old_wedding", "soldier", "sixties", "beach", "porch", *(n for n in (*SNAPS2, *SNAPS3, *SNAPS4) if not n[-1].isdigit() and n[:5] != "baby_" and n[:8] != "instant_")]
"""The grandmother's, forty-five that are no school portraits, oldest first; SNAPS[name].aspect says which lie and which stand. Her children and grandchildren one by one are PEOPLE and SNAPS_SCHOOL."""
SNAPS_SCHOOL = ["anna4", "mark5", "susan4", "david4", "anna6", "mark7", "susan5", "david6", "anna8", "mark8", "susan8", "david9", "anna10", "mark10", "susan10", "david11", "anna13", "mark12", "susan12", "david13",
                "anna15", "mark14", "susan15", "david15", "anna17", "mark17", "susan17", "david17"]
"""Her grandchildren: small portraits, 0.8 wide to 1 high, for frames up to about 0.2 m; by age, no child twice in a row."""
ALBUMS = {
    "ladder": SNAPS_LADDER, "grandmother": [*SNAPS_GRAN, *(n for w in ("robert", "james", "carol") for n in PEOPLE[w]), "baby_anna", "baby_mark", "baby_susan", "baby_david", *SNAPS_SCHOOL],
    "couple": ["church", "firstdance", "moving", "instant_couple"], "icicles": ["matching", "ski", "sailing", "daughter", "gala"], "candles": ["class53", "class61", "class68", "class74", "class82", "class90"],
    "dinner": ["golden", "threegen", "instant_dinner"], "blue": ["pier", "bluecoat", "instant_blue"], "den": ["zoo", "bicycle"], "kids": ["kids_row"], "party": ["friends"], "engineer": ["railway"], "show": ["lawnsanta"], "dark": [],
}
"""Whose photographs hang where: these nowhere else."""
WARES = {
    # What is printed to be sold or read; made by out/v3/wares/src/wares.py
    "box_front": Cell(0, 0, 2.23, 0.5, 2.0), "box_end": Cell(0, 2, 1.16), "manual": Cell(0, 3, 1.43), "planet": Cell(1, 2, 1.36), "horse": Cell(1, 3, 1.29),
    "cereal": Cell(2, 0, 0.71), "record": Cell(2, 1, 1.0), "newspaper": Cell(2, 2, 0.68),
    "tv_week": Cell(3, 3, 0.72, 0.5, 0.5), "flour": Cell(3, 3.5, 0.8, 0.5, 0.5), "box_back": Cell(3.5, 3, 1.16, 0.5, 0.5), "coupon": Cell(3.5, 3.5, 1.44, 0.5, 0.5), "warranty": Cell(3.5, 2.5, 1.48, 0.5, 0.5),
    # In wax crayon, by the girl of the ranch house
    "snowman": Cell(2, 3, 0.77), "family": Cell(3, 0, 1.36), "ladder": Cell(3, 1, 1.29),
    "reindeer": Cell(3, 2, 1.3, 0.5, 0.5), "night": Cell(3, 2.5, 1.33, 0.5, 0.5), "half": Cell(3.5, 2, 1.39, 0.5, 0.5),
}
PRINTS2 = laid("prints2", {
    # Paintings and old prints; the map is of no country there is; two in cross stitch
    "express": 1.45, "cardinal": 0.75, "skaters": 1.45, "surf": 1.45, "cows": 0.75, "roses": 1.2, "cottage": 1.4, "roadmap": 1.3, "stitch_house": 0.85, "stitch_wreath": 1.0, "calendar": 0.66, "poster_space": 0.7,
}, {
    # In crayon and paint, by several children
    "cat_crayon": 1.3, "rocket_crayon": 0.77, "rainbow_crayon": 1.3, "dinosaur_crayon": 1.3, "sleigh_crayon": 1.3, "flowers_crayon": 0.77, "train_crayon": 1.3,
    "poster_band": 0.7, "poster_car": 1.4, "poster_travel": 0.7, "poster_film": 0.7, "post_beach": 1.5, "post_falls": 0.67, "post_city": 1.5, "stitch_bird": 1.0, "topo": 1.0,
})
SPINES = tuple(f"book{i:02d}" for i in range(1, 33))
"""Backs of books, titles running down: 1 to 16 bound (0.035 by 0.23 m or so), 17 to 32 paperbacks (0.024 by 0.175)."""
WARES2 = laid("wares2", {
    "game_castle": 1.4, "game_harvest": 1.4, "puzzle_box": 1.4, "cookie_tin": 1.0,  # lids; the tin's is round, black outside its rim
}, {
    # Covers of books, 0.66 wide to 1 high; magazines; sleeves of records
    "cover_sea": 0.66, "cover_crime": 0.66, "cover_love": 0.66, "cover_cook": 0.75, "cover_birds": 0.72, "cover_child": 1.0, "cover_space": 0.66, "cover_garden": 0.75,
    "mag_home": 0.77, "mag_radio": 0.77, "mag_rail": 0.77, "mag_fish": 0.77, "mag_news": 0.77, "mag_knit": 0.77,
    "lp_choir": 1.0, "lp_piano": 1.0, "lp_polka": 1.0, "lp_jazz": 1.0, "lp_winter": 1.0, "lp_country": 1.0,
    # Fronts of boxes and bags; labels that go round a can, wide
    "tea": 1.3, "crackers": 0.7, "sugar": 0.72, "oats": 0.7, "soap": 0.72, "matches": 1.6, "cocoa": 0.8, "coffee": 2.4, "soup_tomato": 2.2, "soup_pea": 2.2,
    "seed_carrot": 0.7, "seed_poppy": 0.7, "seed_bean": 0.7, "seed_squash": 0.7, "card_robin": 0.72, "card_candle": 0.72, "card_church": 1.35, "stamps": 1.3, "video": 0.55, "playing_card": 0.7,
}, dict.fromkeys(SPINES[:16], 0.15) | dict.fromkeys(SPINES[16:], 0.14))
PRINTS |= PRINTS2
WARES |= WARES2
PRINTS3 = {
    # The retired teachers' (`candles`): the world on varnished linen; what hangs on the refrigerator of the `couple`
    "worldmap": Cell(2.5, 0, 2.0, 0.5, 3.0, "prints3", 1.5), "scan": Cell(2.5, 3, 1.26, 0.5, 0.5, "prints3"),
}
SNAPS6 = {f"y{1953 + i}": Cell((i // 8) / 2, (i % 8) / 2, 0.75, 0.5, 0.5, "prints3") for i in range(40)} | {"bench31": Cell(3, 3, 1.0, 0.5, 1.0, "prints3"), "schoolsteps": Cell(2.5, 3.5, 1.0, 0.5, 0.5, "prints3")}
"""Forty class photographs, one a year, upright, all on the same steps; two children in one bench; the steps with nobody on them."""
PRINTS |= PRINTS3
SNAPS |= SNAPS6
ALBUMS["candles"] += SNAPS6
SNAPS_PARTY = {f"party{77 + i}": Cell(0.5 * (i // 4), i % 4, 1.333, 0.5, 1.0, "wares3", 0.5) for i in range(19)} | {
    # Instant prints with their rims: tonight's three, and the one that comes with the flash
    "party_t1": Cell(2, 3, 0.82, 0.5, 0.5, "wares3"), "party_t2": Cell(2, 3.5, 0.82, 0.5, 0.5, "wares3"), "party_t3": Cell(2.5, 1, 0.82, 0.5, 0.5, "wares3"), "party_new": Cell(2.5, 0, 0.82, 0.5, 1.0, "wares3"),
}
"""The party's (`party`): the same corner every Christmas Eve from 1977 to 1995, and one plain chair in front that is always kept free."""
SNAPS |= SNAPS_PARTY
ALBUMS["party"] += SNAPS_PARTY
NINETIES = {
    # What tools/kit/nineties.py puts on its things; drawn by out/v6/nineties/prints/sheet.py
    "n_cover": Cell(0, 0, 0.75, 0.5, 0.75, "nineties", 1.0), "n_spread": Cell(0, 0.75, 1.5, 0.5, 2.0, "nineties", 1.5), "n_photo": Cell(1, 0, 1.4, 0.5, 0.75, "nineties", 0.5),
    **{f"n_at_{h}": Cell(0.375 * (i // 3), 2.75 + 0.4140625 * (i % 3), 1.333, 0.5, 0.4140625, "nineties", 0.375) for i, h in enumerate(("show", "couple", "icicles", "dark", "candles", "kids", "blue", "engineer", "party", "grandmother", "den", "dinner"))},  # every other house of the street, as she films it
    "n_mc1": Cell(1.5, 0, 2.1, 0.5, 1.0, "nineties", 0.5), "n_mc2": Cell(1.5, 1, 2.1, 0.5, 1.0, "nineties", 0.5), "n_vhs1": Cell(1.5, 2, 1.7, 0.5, 1.0, "nineties", 0.5), "n_vhs2": Cell(1.5, 3, 1.7, 0.5, 1.0, "nineties", 0.5),
    **{f"n_spine{i + 1}": Cell(2 + 0.1875 * (i % 4), 1.5 * (i // 4), 8.0, 0.5, 1.5, "nineties", 0.1875) for i in range(8)}, "n_envelope": Cell(2, 3, 1.35, 0.5, 1.0, "nineties", 0.75),
    "n_keys": Cell(2.75, 0, 3.36, 0.5, 2.5, "nineties", 0.8125), "n_dial": Cell(2.75, 2.5, 4.4, 0.5, 1.5, "nineties", 0.375), "n_machine": Cell(3.125, 2.5, 4.1, 0.5, 1.5, "nineties", 0.4375),
    "n_camera": Cell(3.5625, 0, 2.3, 0.5, 1.0, "nineties", 0.4375), "n_card": Cell(3.5625, 1, 2.3, 0.5, 1.0, "nineties", 0.4375), "n_game": Cell(3.5625, 2, 1.15, 0.5, 0.5, "nineties", 0.4375), "n_screen": Cell(3.5625, 2.5, 3.4, 0.5, 1.5, "nineties", 0.4375),
}
WARES |= NINETIES
SHEETS = {"prints": PRINTS, "snaps": SNAPS, "wares": WARES}
"""By kind, all sheets of it together."""
MARGIN = {2.0: 6 / 256, 1.0: 6 / 256, 0.5: 4 / 256, 0.125: 2 / 256, 3.0: 6 / 256}
"""In quarters of the sheet, by a cell's size: round every picture its own edge colour, so that seen from afar it does not take its neighbour's."""
MARGIN |= {1.5: 3 / 256, 2.5: 3 / 256, 0.75: 3 / 256, 0.4140625: 2 / 256}
GIVE = 1.1
"""So much a picture may be stretched to fit its frame; what is still missing is cut off."""

# Moulding, from the wall outward and in to the picture: how far in (shares of the frame's width) and how far out (shares of its thickness).
MOULDING = ((0.0, 0.0), (0.0, 0.55), (0.1, 0.86), (0.28, 1.0), (0.46, 0.9), (0.56, 0.66), (0.78, 0.6), (0.9, 0.72), (1.0, 0.62), (1.0, 0.3))
SLIM = ((0.0, 0.0), (0.0, 0.7), (0.22, 1.0), (0.7, 0.92), (1.0, 0.62), (1.0, 0.3))
ALONG_V = ("oak",)
"""Woods whose grain runs up their picture; the rest have it lying."""


def corners(w: float, h: float, y: float) -> np.ndarray:
    """Counterclockwise as seen from in front, from the lower left."""
    return np.array([(-w / 2, y, -h / 2), (w / 2, y, -h / 2), (w / 2, y, h / 2), (-w / 2, y, h / 2)])


def material(sheet: str, name: str) -> str:
    """What a picture's faces are made of: the sheet it lies on."""
    return SHEETS[sheet][name].sheet or sheet


def where(sheet: str, name: str, w: float, h: float, flip: bool = False) -> tuple[float, float, float, float]:
    """The part of its sheet that fills w by h with this picture: u and v of its lower left corner, then of its upper right one."""
    c = SHEETS[sheet][name]
    over = w / h / c.aspect
    keep = min(1.0, GIVE * min(over, 1 / over))
    u0, u1, v0, v1 = 0.0, 1.0, 0.0, 1.0
    if over < 1:
        u0, u1 = (1 - keep) / 2, (1 + keep) / 2
    else:  # v up
        v1 = 1 - (1 - keep) * c.look
        v0 = v1 - keep
    m = MARGIN[c.size]
    high = c.high or c.size
    wide, tall, left, low = c.size - 2 * m, high - 2 * m, c.column + m, 4 - c.row - high + m
    u0, u1 = ((left + q * wide) / 4 for q in ((u1, u0) if flip else (u0, u1)))
    v0, v1 = ((low + q * tall) / 4 for q in (v0, v1))
    return u0, v0, u1, v1


def hang(p: Mesh, sheet: str, name: str, w: float, h: float, y: float = -0.008, flip: bool = False) -> None:
    """One picture, w by h, middle at the origin, facing -y. flip: its mirror image, so that one may hang twice in a house."""
    u0, v0, u1, v1 = where(sheet, name, w, h, flip)
    p.add(corners(w, h, y), [range(4)], material(sheet, name), PLAIN, np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)]))


def lid(p: Mesh, sheet: str, name: str, r: float, z: float = 0.0, n: int = 24, look: tuple[float, float] = (0.5, 0.5), zoom: float = 1.0, tint: Tint = PLAIN) -> None:
    """The largest round piece of a picture, lying face up at z: the lid of a tin (`cookie_tin`), a plate, a coaster. look: its middle, across and up; zoom: below 1 a smaller piece."""
    a = SHEETS[sheet][name].aspect
    half = np.array([min(1.0, 1 / a), min(1.0, a)]) * zoom / 2
    mid = np.clip(look, half, 1 - half)
    t = np.arange(n) / n * 2 * math.pi
    u0, v0, u1, v1 = where(sheet, name, a, 1.0)
    at = mid + np.c_[np.cos(t), np.sin(t)] * half
    p.add(np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)], [range(n)], material(sheet, name), tint, [u0, v0] + at * [u1 - u0, v1 - v0])


def covered(p: Mesh, sheet: str, name: str, w: float, h: float, at: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int = 4, nv: int = 4, tint: Tint | np.ndarray = PLAIN, part: tuple[float, float] = (0.0, 1.0)) -> None:
    """A picture on something that is not flat: at(u, v), both 0 to 1 from the lower left, gives its points (n, 3). w and h: its size laid out flat. part: from where to where across it, for one page of two."""
    u0, v0, u1, v1 = where(sheet, name, w, h)
    u, v = (k.ravel() for k in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
    n = nu + 1
    across = part[0] + (part[1] - part[0]) * u
    p.add(at(u, v), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)], material(sheet, name), tint, np.c_[u0 + (u1 - u0) * across, v0 + (v1 - v0) * v], True)


def moulding(p: Mesh, w: float, h: float, border: float, thick: float, mat: str, tint: Tint = PLAIN, profile: Sequence[tuple[float, float]] = MOULDING) -> None:
    """A frame w by h over all, its back at y 0: four lengths of one profile, mitred, grain along each."""
    rings = [corners(w - 2 * border * s, h - 2 * border * s, -thick * d) for s, d in profile]
    q = np.array(profile) * [border, thick]
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = len(rings)
    for side in range(4):
        a, b = side, (side + 1) % 4
        way = rings[0][b] - rings[0][a]
        way /= np.linalg.norm(way)
        v = np.vstack([np.stack([r[a], r[b]]) for r in rings])
        far = np.array([[(r[a] @ way), (r[b] @ way)] for r in rings]).ravel() + 0.37 * side
        cross = np.repeat(run, 2) + 0.11 * side
        uv = np.stack([cross, far] if mat in ALONG_V else [far, cross], -1)
        p.add(v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n - 1)], mat, tint, uv, smooth=True)


def framed(p: Mesh, sheet: str, name: str, w: float, h: float | None = None, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.02, mount: float = 0.0, glass: bool = True, stand: bool = False,
           thick: float | None = None, flip: bool = False, board: Tint | None = None) -> None:
    """A picture in its frame, w by h over all (h left out: as its picture wants it), hung at y 0 with its middle at the origin, or standing on z 0. frame: the material, `paper` for a loose print with a white rim.
    mount: width of the card between, its opening cut on the slant; board: its colour. The glass itself is not there: `snaps` is smooth and mirrors the room, `prints` is not, and with glass the card shines too."""
    rim = 2 * (border + mount)
    if h is None:
        h = (w - rim) / SHEETS[sheet][name].aspect + rim
    if stand:  # on its lower back edge and a strut
        p.push((0, 0, 0), pitch=-9)
        p.push((0, 0, h / 2))
    if frame == "paper":
        v = np.vstack([corners(w, h, -0.0008), corners(w - 2 * border, h - 2 * border, -0.0008)])
        p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "paper", tint)
        hang(p, sheet, name, w - 2 * border, h - 2 * border, -0.0008, flip)
    else:
        t = thick or min(0.028, max(0.011, border * 0.75))
        moulding(p, w, h, border, t, frame, tint, SLIM if min(w, h) < 0.24 else MOULDING)
        a, c, lip = w - 2 * border, h - 2 * border, -t * 0.32
        if mount:
            cut = 0.0022
            v = np.vstack([corners(a, c, lip), corners(a - 2 * mount, c - 2 * mount, lip), corners(a - 2 * mount - cut, c - 2 * mount - cut, lip + cut)])
            card = "trim" if glass else "plaster"  # light enough to be cream: `paint` and `paper` end at a mid grey
            p.add(v[:8], [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], card, board or srgb("#d2c6aa", card))
            p.add(v[4:], [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "trim", srgb("#ece6d8", "trim"))
            a, c, lip = a - 2 * mount - cut, c - 2 * mount - cut, lip + cut
        hang(p, sheet, name, a, c, lip, flip)
    if stand:
        back = srgb("#3a3028", "paper")
        p.poly(corners(w, h, -0.0002)[::-1], "paper", back)
        p.pop()
        p.pop()
        s, k = math.sin(math.radians(9)), math.cos(math.radians(9))
        e, z = min(0.02, w * 0.12), 0.62 * h
        q = [(-e, z * s, z * k), (e, z * s, z * k), (e, z * s + 0.3 * h, 0), (-e, z * s + 0.3 * h, 0)]
        p.poly(q, "paper", back)
        p.poly(q[::-1], "paper", back)


CREDITS = """
snow         George Henry Durrie, Red School House (Country Scene), 1858. The Metropolitan Museum of Art, CC0. https://www.metmuseum.org/art/collection/search/10805
bridge       Carol M. Highsmith, Covered bridge in rural Vermont, 1980-2006. Library of Congress, no known restrictions (public domain). https://lccn.loc.gov/2011631476
ship         James E. Buttersworth, published by Nathaniel Currier, Clipper Ship "Flying Cloud", 1852. The Metropolitan Museum of Art, CC0. https://www.metmuseum.org/art/collection/search/769236
ducks        Robert Havell after John James Audubon, Mallard Duck, 1834. National Gallery of Art, CC0. https://commons.wikimedia.org/wiki/File:Robert_Havell_after_John_James_Audubon,_Mallard_Duck,_1834,_NGA_32359.jpg
fruit        Emilie Preyer, Still Life with Fruit, 1873. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1915.723
flowers      Odilon Redon, Vase of Flowers, about 1905. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1935.233
barn         Carol M. Highsmith, Red barn, 1980-2006. Library of Congress, no known restrictions (public domain). https://lccn.loc.gov/2015645961
lighthouse   Detroit Photographic Co., The Nubble, York, Maine, 1901 (photochrom). Library of Congress, public domain. https://lccn.loc.gov/2008679621
sampler      Eliza Ryan, Sampler, 1852. The Art Institute of Chicago, CC0. https://www.artic.edu/artworks/4740
botanical    Pierre-Joseph Redoute, Pasture Rose (Rosa Carolina Corymbosa), 1817-24. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1959.15
map          R. Gray, Map of North America (Handkerchief), 1811. The Art Institute of Chicago, CC0. https://www.artic.edu/artworks/77855
angel        Sandro Botticelli, Virgin and Child with an Angel, 1475-85. The Art Institute of Chicago, CC0. https://www.artic.edu/artworks/80530
card         Anonymous, Christmas, 1874. The Metropolitan Museum of Art, CC0. https://www.metmuseum.org/art/collection/search/768558
autumn       Currier & Ives, American Homestead, Autumn, 1869. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1946.448.1
crayon_*     our own
wares        our own, set and drawn by out/v3/wares/src/wares.py; camcorder and cereal modelled by shots.py beside it, the other photographs taken on the page itself. Only the horse is not:
             NutzerAusBerlin, Buchfart Portrait weisses Pferd. CC0. https://commons.wikimedia.org/wiki/File:Buchfart_Portrait_wei%C3%9Fes_Pferd.jpg
express      Charles Parsons, published by Currier & Ives, The Express Train, 1859. The Metropolitan Museum of Art, CC0. https://www.metmuseum.org/art/collection/search/358903
cardinal     Robert Havell after John James Audubon, Cardinal Grosbeak, 1833. National Gallery of Art, CC0. https://commons.wikimedia.org/wiki/File:Robert_Havell_after_John_James_Audubon,_Cardinal_Grosbeak,_1833,_NGA_32300.jpg
skaters      Charles Parsons, published by Currier & Ives, Central Park, Winter: The Skating Pond, 1862. The Metropolitan Museum of Art, CC0. https://www.metmuseum.org/art/collection/search/339890
surf         Winslow Homer, Early Morning After a Storm at Sea, 1900-03. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1924.195
cows         Paulus Potter, Two Cows and a Young Bull beside a Fence in a Meadow, 1647. The Art Institute of Chicago, CC0. https://www.artic.edu/artworks/146953
roses        Henri Fantin-Latour, Roses in a Bowl, 1881. The Art Institute of Chicago, CC0. https://www.artic.edu/artworks/20534
cottage      Currier & Ives, American Homestead, Summer, 1869. The Cleveland Museum of Art, CC0. https://www.clevelandart.org/art/1946.448.3
prints2      the rest our own, drawn by out/v4/pictures/src/prints2.py; in the calendar Currier & Ives, The Snow Storm, about 1864 (The Art Institute of Chicago, CC0, 61279); in poster_travel and post_falls Albert Bierstadt, The Rocky
             Mountains, Lander's Peak, 1863 (The Met, CC0, 10154); in poster_film and post_city Currier & Ives, Steamboats Passing at Midnight, 1868-74 (The Met, CC0, 662124); in post_beach Claude Monet, Cliff Walk at Pourville, 1882
             (Chicago, CC0, 14620); in poster_band Harald Sohlberg, Fisherman's Cottage, 1906 (Chicago, CC0, 152437).
wares2       our own, set and drawn by out/v4/pictures/src/wares2.py. In them, all CC0: from the Met: Homer, Northeaster (11130, cover_sea), Kensett, Hudson River Scene (11310, tea), Bierstadt as above (puzzle_box); from Cleveland: Armand Point,
             Quais de Seine en nocturne (2022.95, cover_crime), Renoir, Roses in a Vase (1941.14, cover_love), Homer, Leaping Trout (1973.142, mag_fish), Inness, A Winter Sky (1927.388, mag_news, lp_country) and Harvest Time (1939.234,
             game_harvest), Ruysdael, Castle on a River (1973.2, game_castle), Currier & Ives, American Homestead, Winter and Spring (1946.448.4 and .2, mag_home, lp_winter, cookie_tin); from Chicago: Monet, Water Lily Pond (87088,
             cover_garden), Lucas after Constable, Salisbury Cathedral from the Meadows (2171, lp_choir), Sohlberg as above (lp_piano), The Snow Storm as above (card_robin); cardinal, express and others of these on the stamps, with
             Audubon, Peregrine Falcons (Cleveland, 1964.351).
snaps2 to 5  generated pictures (OpenAI image generation through Codex, December 2026) of people who do not exist, a hundred and twelve; cut, their faces smeared and aged by out/v4/pictures/src/snaps.py. Faces found by YuNet (MIT licence).
prints3      generated pictures (OpenAI image generation through Codex, December 2026) of people who do not exist, their faces blurred, and of a wall map of no publisher; laid by out/v5/candles/prints/src/sheet3.py.
snaps6       generated pictures (OpenAI image generation through Codex, December 2026), three photographs of people who do not exist and a painting for a carton; the baker's face smeared. out/v5/engineer/prints.
wares3       generated pictures (OpenAI image generation through Codex, December 2026) of people who do not exist, made over our own render of the room, their faces smeared; laid by out/v5/party/prints/sheet.py.
nineties     our own, set and drawn by out/v6/nineties/prints/sheet.py; what the catalogue sells and what is in the photographs are renders of our own things and rooms.
snaps        generated pictures (OpenAI image generation through Codex, December 2026) of people who do not exist, all twenty-eight; cut, their faces smeared and aged by out/v3/prints/src/snaps.py.
"""
