"""Every material there is. An asset's material slots carry these names and nothing else; the page draws them all with one shader, by number.

`metres`: how much of the surface one tile of the texture covers. `source`: folder in out/assets/textures, or None where textures.py makes it up.
`base`: mean colour (sRGB) the texture is brought to, None keeps its own. The colour attribute `tint` multiplies it: 0.5 leaves it as it is, 1 doubles it.
`rough`: mean roughness, 0 to 1. `bump`: strength of the relief. Order is the number the page knows them by: add at the end, never reorder.
"""

from __future__ import annotations

from typing import NamedTuple


class Stuff(NamedTuple):
    metres: float
    source: str | None
    base: tuple[int, int, int] | None = None
    rough: float = 0.8
    bump: float = 1.0
    kind: str = "matt"
    """matt; snow (its own shading); lit (gives light: tint is its colour, tint alpha its strength over 8); screen (a television); cloth (lets light through, for curtains and shades);
    leaf (cut out: the relief's blue is how solid it is, not roughness)"""
    calm: float = 0.0
    """How far the photograph's own light and dark is drawn toward its mean: old varnish and faded paper have less of it than a scan under studio lamps."""
    turned: bool = False
    """The photograph lies on its side."""


PALETTE: dict[str, Stuff] = {
    "snow": Stuff(2.0, None, (228, 231, 236), 0.9, 1.0, "snow"),
    # Outdoors
    "siding": Stuff(0.8128, None, (205, 203, 196), 0.55, 1.0),  # vinyl or aluminium, eight boards of 4 inches; long way of the board along u
    "siding_wide": Stuff(1.6256, None, (205, 203, 196), 0.6, 1.0),  # eight boards of 8 inches
    "brick": Stuff(1.15, "red_brick_03", None, 0.85, 1.0),
    "brick_old": Stuff(1.6, "brick_wall_09", None, 0.85, 1.0),
    "brick_tan": Stuff(1.15, "red_brick_03", (176, 146, 108), 0.85, 1.0),
    "shingle": Stuff(2.4, "grey_roof_01", None, 0.92, 1.0),
    "trim": Stuff(1.0, None, (212, 210, 204), 0.5, 0.35),  # painted wood: corner boards, frames, columns, gutters
    "paint": Stuff(1.0, None, (128, 128, 128), 0.38, 0.35),  # neutral, to be tinted: doors, shutters, mailboxes, metal furniture
    "concrete": Stuff(2.0, "Concrete034", None, 0.9, 0.7),
    "asphalt": Stuff(2.0, "asphalt_02", None, 0.9, 0.8),
    "wood_raw": Stuff(1.2, "rough_wood", None, 0.88, 1.0),  # poles, logs, sheds
    "planks": Stuff(1.6, "weathered_planks", None, 0.85, 1.0),
    "bark_maple": Stuff(1.2, "trident_maple_bark", (112, 98, 86), 0.92, 1.0),
    "bark_spruce": Stuff(1.0, "pine_bark", (104, 88, 76), 0.92, 1.0),
    "bark_birch": Stuff(1.0, "Bark012", (196, 190, 180), 0.8, 0.8),
    "needles": Stuff(0.6, None, (58, 86, 50), 0.7, 1.0),  # the dark mass inside a bush or a wreath
    "metal": Stuff(1.0, None, (128, 128, 130), 0.35, 0.3),  # galvanised or bare: neutral, to be tinted
    "chrome": Stuff(1.0, None, (170, 172, 176), 0.12, 0.1),
    "car": Stuff(1.0, None, (128, 128, 128), 0.16, 0.1),  # car paint, to be tinted
    "rubber": Stuff(1.0, None, (34, 34, 36), 0.8, 0.5),
    "glass_dark": Stuff(1.0, None, (12, 14, 18), 0.08, 0.05),  # car windows, unlit windows
    "ice": Stuff(3.0, "Ice003", (150, 170, 185), 0.1, 0.4),
    # Indoors
    "plaster": Stuff(2.0, "PaintedPlaster017", (214, 206, 190), 0.9, 0.4),
    "wallpaper": Stuff(0.62, "floral_jacquard", (196, 180, 150), 0.82, 0.12, calm=0.55, turned=True),
    "panelling": Stuff(1.6, "weathered_planks", (118, 74, 40), 0.42, 0.45, calm=0.4),  # the basement's
    "carpet": Stuff(0.9, "Carpet016", (172, 152, 122), 0.98, 1.0),
    "oak": Stuff(0.9, "oak_veneer_01", (164, 108, 58), 0.4, 0.3, calm=0.45),
    "walnut": Stuff(0.8, "Wood066", None, 0.36, 0.3, calm=0.62),
    "floral": Stuff(0.7, "quatrefoil_jacquard_fabric", (168, 128, 104), 0.95, 0.8),
    "plaid": Stuff(0.5, "Fabric051", None, 0.95, 0.8, calm=0.5),
    "cloth_plain": Stuff(0.6, None, (128, 128, 128), 0.95, 0.8),  # to be tinted
    "wool": Stuff(0.35, "knitted_fleece", (140, 140, 140), 1.0, 1.0),  # scarves, mittens, blankets; to be tinted
    "linoleum": Stuff(1.2, None, (190, 180, 160), 0.3, 0.2),
    "paper": Stuff(1.0, "Paper003", (150, 150, 150), 0.7, 0.3),  # wrapping paper, books, cards, pictures: colour by tint
    "plastic": Stuff(1.0, None, (128, 128, 128), 0.32, 0.2),
    "tinsel": Stuff(0.2, None, (190, 190, 195), 0.2, 1.0),
    # What gives light, and what lets it through
    "lit": Stuff(1.0, None, (255, 255, 255), 0.6, 0.0, "lit"),
    "screen": Stuff(1.0, None, (255, 255, 255), 0.2, 0.0, "screen"),
    "curtain": Stuff(0.5, None, (220, 214, 200), 0.95, 0.5, "cloth"),
    # Sprays of needles cut out of a picture, for evergreens within reach. The tile is the whole picture, so `tile` coordinates run 0 to 1 over it: three sprays, stem at the right, tip at the
    # left (u and v up from the lower left): small 0.29..0.71 x 0.73..0.94, middle 0.075..0.895 x 0.39..0.69, large 0.04..0.93 x 0.02..0.36. The page leaves out what lies between the needles.
    "sprig": Stuff(1.0, "LeafSet019", (52, 74, 50), 0.7, 0.8, "leaf"),
    # Since round three. Glazed clay (lamp feet, cups, basins), baked enamel (stoves, refrigerators, tubs), both to be tinted; tiles behind a sink; a small print for wallpaper; crochet, cut out like sprigs.
    "glaze": Stuff(1.0, None, (128, 128, 128), 0.1, 0.12),
    "enamel": Stuff(1.0, None, (205, 202, 192), 0.2, 0.2),
    "tile": Stuff(0.6, None, (200, 196, 184), 0.14, 0.5),  # four by four, joints of 4 mm
    "wallpaper_small": Stuff(0.42, None, (206, 192, 164), 0.82, 0.1),  # sprigs on a stripe
    "lace": Stuff(0.24, None, (226, 218, 200), 0.95, 0.6, "leaf"),  # white cotton rounds, joined: doilies, tablecloths, covers, curtains that hide nothing
    # Whole pictures, sixteen to a sheet: `tile` runs 0 to 1 over it, row 0 at the top. tools/kit/prints.py says which is where. Tint 0.5 leaves them as they are.
    "prints": Stuff(1.0, "prints", None, 0.6, 0.3),
    "snaps": Stuff(1.0, "snaps", None, 0.35, 0.1),
    "wares": Stuff(1.0, "wares", None, 0.45, 0.2),  # packaging, papers, posters, children's drawings
    # Since round four: more of the same, six sheets
    "snaps2": Stuff(1.0, "snaps2", None, 0.35, 0.1),
    "snaps3": Stuff(1.0, "snaps3", None, 0.35, 0.1),
    "snaps4": Stuff(1.0, "snaps4", None, 0.35, 0.1),
    "snaps5": Stuff(1.0, "snaps5", None, 0.35, 0.1),
    "prints2": Stuff(1.0, "prints2", None, 0.6, 0.3),
    "wares2": Stuff(1.0, "wares2", None, 0.45, 0.2),
    # For the trees of the woods, which have it in the place of `sprig` (src/world/trees.ts): it covers more, and less has to be drawn behind it. Close to a lamp the other is finer.
    "sprig_wild": Stuff(1.0, "SpruceSet", (52, 74, 50), 0.7, 0.8, "leaf"),
    "plush": Stuff(0.35, None, (140, 140, 140), 1.0, 1.0),  # the fur of stuffed animals (tools/kit/plush.py), to be tinted
    "prints3": Stuff(1.0, "prints3", None, 0.45, 0.2),  # the retired teachers': forty class photographs, a wall map, the bench of 1931
    "snaps6": Stuff(1.0, "snaps6", None, 0.35, 0.1),  # the signalman's four, large
    "cat_eye": Stuff(1.0, None, (128, 128, 128), 0.3, 0.0),  # reflectors: dull until the visitor's own lamp finds them (src/world/solids.ts)
    "wares3": Stuff(1.0, "wares3", None, 0.35, 0.1),  # the party's: nineteen photographs of one picture, tonight's, labels
    "nineties": Stuff(1.0, "nineties", None, 0.4, 0.15),  # tools/kit/nineties.py: a mail-order catalogue, labels of tapes, a radio's scale, keys, prints out of an envelope
}
NUMBER = {name: i for i, name in enumerate(PALETTE)}

# Old bulbs: colour of the light they give, linear sRGB, brightest channel 1, and how much light they give against a clear one of the same watts (as seen, not as watts).
# From docs/research/real-place.md 3.3: a black body at 2400 K through coloured glass. By those numbers amber drowns everything, since blue is a fortieth of it; but eyes used to the dark, and
# memory, see the jewels first. So amber and orange are held back here and red, green and blue helped a little. None of them is pure: old paint and glass let some of the wire's own warm
# white through, and it is that which keeps them from looking like LEDs.
BULB = {
    "white": ((1.0, 0.42, 0.09), 0.8),
    "amber": ((1.0, 0.28, 0.012), 0.5),  # sold as yellow
    "orange": ((1.0, 0.115, 0.008), 0.36),
    "red": ((1.0, 0.04, 0.012), 0.27),
    "green": ((0.26, 1.0, 0.13), 0.18),
    "blue": ((0.045, 0.2, 1.0), 0.042),
    "pink": ((1.0, 0.09, 0.12), 0.2),
}
LUMENS = {"c9": 22.0, "c7": 15.0, "mini": 1.7, "icicle": 1.7, "candle": 16.0, "bubble": 14.0}
"""Of a clear one, held to two thirds of the real 35 and 22: the walls behind a string must stay darker than the string. A table lamp of 60 W gives 830 and is 1.0 in the units of light used here."""
UNIT = 830.0
ORDER = ("red", "blue", "green", "orange", "amber")
"""How C7 and C9 strings came from the factory; one bulb in eight has since been replaced by whatever was in the box."""


def strength(kind: str, color: str) -> tuple[float, float, float]:
    """Linear light of one bulb, all of it, against a table lamp whose luminance is 1."""
    c, much = BULB[color]
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    k = LUMENS[kind] / UNIT * much / y
    return (c[0] * k, c[1] * k, c[2] * k)


SIZE = {"c9": (0.0145, 0.052), "c7": (0.012, 0.037), "mini": (0.00275, 0.014), "icicle": (0.00275, 0.014), "candle": (0.012, 0.037), "bubble": (0.0025, 0.1)}
"""Radius and length of the glass, metres."""
