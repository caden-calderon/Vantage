# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow"]
# ///
"""Lays out the neighborhood: road, lots, what stands where, the lie of the land.

usage: uv run tools/plan.py        writes plan/plan.json, plan/ground.npy, plan/kind.npy and a drawing, out/plan.png

Page axes: x right, z toward the viewer at yaw 0, y up, metres. An asset's front faces +z at yaw 0, and yaw turns it as three.js does:
its own (x, z) lands on (x cos + z sin, -x sin + z cos). The whole plan is one tile of W by D that repeats without end.
"""

import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from walks import Cleared, sledge, tyres

ROOT = Path(__file__).resolve().parents[1]
W, D = 320.0, 288.0
"""The tile. The ground's pictures have whole texels in a metre; flakes repeat every 32, 16 and 6.4 m, so both divide by all of these. src/world/layout.ts says the same."""
W0, D0 = 256.0, 224.0
"""What it was until round four. Everything inside still lies where it lay then; what came round it is only woods."""
FINE = 4
"""Cells of the ground's height in a metre."""
A, B, POWER, BEND = 58.0, 36.0, 2.35, 5.0
ROAD = 3.9
"""Half the road's width."""
SETBACK = 15.5
"""From the road's middle to a house's front."""

rng = np.random.default_rng(1224)

# Going round clockwise as seen from above, from the east end. type: what tools/houses builds; drive: the middle of the driveway from the middle of the front;
# wide: its width; yard: things standing on the lot, in the lot's own axes (x to the right as seen from the street is -x here, z toward the street).
HOUSES = [
    {"name": "show", "type": "raised-ranch", "drive": 4.6, "wide": 5.6},
    {"name": "couple", "type": "ranch-brick", "drive": 9.0, "wide": 3.0},
    {"name": "icicles", "type": "front-gable", "drive": 7.4, "wide": 5.4},
    {"name": "dark", "type": "ranch-small", "drive": 6.2, "wide": 3.0},
    {"name": "candles", "type": "colonial", "drive": 8.8, "wide": 3.0},
    {"name": "kids", "type": "split-level", "drive": -6.4, "wide": 5.2},
    {"name": "blue", "type": "cape", "drive": 7.4, "wide": 2.8},
    {"name": "engineer", "type": "two-storey", "drive": -6.6, "wide": 5.4},
    {"name": "party", "type": "ranch-long", "drive": -8.4, "wide": 3.4},
    {"name": "grandmother", "type": "cape-dormers", "drive": -7.6, "wide": 2.8},
    {"name": "den", "type": "split-foyer", "drive": 5.0, "wide": 5.4},
    {"name": "dinner", "type": "colonial-brick", "drive": -9.2, "wide": 3.0},
    {"name": "ladder", "type": "ranch-gable", "drive": 6.8, "wide": 5.0},
]


CARS = {"van", "wagon", "sedan_old", "sedan_new", "sedan_buried", "pickup"}
"""Drawn up on drives; the rest of what stands in the yards is below."""
YARDS = {
    # A front lawn full of plastic people, all lit.
    "show": [("figure_santa", -7.6, 3.4, 0.2), ("figure_snowman", -2.4, 3.0, -0.1), ("figure_deer", -5.0, 4.6, 0.35), ("figure_deer", -4.0, 5.0, 0.2), ("figure_candle", -1.2, 1.6, 0),
             ("figure_candle", 1.4, 1.6, 0), ("figure_nativity", -8.6, 6.6, 0.4), ("figure_cane", -3.0, 6.4, 0), ("figure_cane", -6.6, 6.4, 0), ("snowman_a", -4.6, 8.0, 0.25), ("van", 5.9, 6.2, 3.14)],
    "couple": [("sedan_old", 9.0, 4.6, 3.14), ("birdbath", -5.2, 5.4, 0)],
    "icicles": [("sapling_lit", -6.0, 5.0, 0), ("sapling_lit", 2.2, 5.2, 0.8), ("wagon", 6.2, 5.6, 0)],
    # Nobody has shovelled here for days; the paper lies where it was thrown.
    "dark": [("newspapers", 3.4, 8.6, 0.4), ("sedan_buried", 6.2, 5.0, 3.14)],
    "candles": [("sedan_new", 8.8, 4.0, 3.14)],
    "kids": [("snowfort", 4.6, 6.6, 0.3), ("snowman_b", 1.0, 7.4, -0.3), ("snowman_small", 2.2, 8.0, -0.2), ("sled_plastic", 6.8, 4.0, 1.2), ("van", -6.0, 5.4, 3.14), ("hoop", -9.6, 3.0, 0)],
    "blue": [("sedan_old", 7.4, 4.4, 3.14)],
    "engineer": [("wagon", -6.0, 6.0, 0), ("figure_star", 4.6, 5.4, 0)],
    # Company: more cars than the drive can hold.
    "party": [("sedan_new", -9.6, 6.6, 3.14), ("sedan_old", -7.0, 6.0, 3.14), ("cooler", 1.6, 1.4, 0.2)],
    "grandmother": [("figure_nativity", 3.4, 4.2, 0), ("birdbath", -2.6, 6.2, 0)],
    "den": [("pickup", 5.6, 6.0, 3.14), ("snowman_a", -5.2, 6.8, 0.1)],
    "dinner": [("sedan_new", -9.2, 5.8, 3.14), ("sedan_old", -9.2, 0.4, 3.14)],
    # Someone was up there a moment ago.
    "ladder": [("ladder_leaning", -3.6, 0.55, 0), ("lightbox", -2.6, 1.6, 0.3), ("wagon", 6.6, 5.2, 3.14)],
}


def road(t: np.ndarray) -> np.ndarray:
    """The road's middle, t from 0 to 2 pi."""
    c, s, e = np.cos(t), np.sin(t), 2 / POWER
    x = A * np.sign(c) * np.abs(c) ** e
    z = B * np.sign(s) * np.abs(s) ** e
    return np.stack([x, z + BEND * ((x / A) ** 2 - 0.5)], -1)


def even(points: np.ndarray, n: int) -> np.ndarray:
    """The same closed line with n points equally far apart."""
    p = np.vstack([points, points[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(at, s, p[:, k]) for k in (0, 1)], -1)


N = 1024
line = even(road(np.linspace(0, 2 * np.pi, 20000, endpoint=False)), N)
line = np.stack([ndimage.gaussian_filter1d(line[:, k], 6, mode="wrap") for k in (0, 1)], -1)
along = np.roll(line, -1, 0) - np.roll(line, 1, 0)
length = float(np.hypot(*np.diff(np.vstack([line, line[:1]]), axis=0).T).sum())
along /= np.hypot(*along.T)[:, None]
out = np.stack([along[:, 1], -along[:, 0]], -1)
if (out * line).sum() < 0:
    out = -out


def at(u: float, off: float) -> tuple[float, float, float]:
    """A place u of the way round, `off` metres outside the road's middle, and the yaw that faces the road there."""
    i = u % 1 * N
    j = int(i)
    f = i - j
    p = line[j % N] * (1 - f) + line[(j + 1) % N] * f
    n = out[j % N] * (1 - f) + out[(j + 1) % N] * f
    n /= np.hypot(*n)
    return float(p[0] + n[0] * off), float(p[1] + n[1] * off), float(np.arctan2(-n[0], -n[1]))


def place(x: float, z: float, yaw: float, lx: float, lz: float) -> tuple[float, float]:
    """From an asset's own axes to the plan's."""
    c, s = np.cos(yaw), np.sin(yaw)
    return float(x + lx * c + lz * s), float(z - lx * s + lz * c)


# Lots are spaced along the line the fronts stand on, not along the road: at the ends of the oval the road is shorter.
fronts = line + out * SETBACK
step = np.hypot(*(np.roll(fronts, -1, 0) - fronts).T)
round_ = np.r_[0, np.cumsum(step)]
us = [float(np.interp((k + 0.5) / len(HOUSES) * round_[-1], round_, np.arange(N + 1) / N)) for k in range(len(HOUSES))]
lots = []
for k, (u, h) in enumerate(zip(us, HOUSES)):
    x, z, yaw = at(u, SETBACK + rng.uniform(-0.8, 1.2))
    lots.append({**h, "x": x, "z": z, "yaw": yaw + float(rng.uniform(-0.03, 0.03)), "u": u, "rise": float(rng.uniform(0.45, 0.95))})

# --- The land, on cells of 1/FINE m, as the page lays it: column is x, row is z, from -W/2 and -D/2.
nx, nz = int(W * FINE), int(D * FINE)
gx, gz = np.meshgrid((np.arange(nx) + 0.5) / FINE - W / 2, (np.arange(nz) + 0.5) / FINE - D / 2)


def smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(size: float, seed: int) -> np.ndarray:
    """Soft lumps about `size` metres across, spread of one, repeating with the tile."""
    def lumps(rows: int, columns: int, seed_: int) -> np.ndarray:
        n = ndimage.gaussian_filter(np.random.default_rng(seed_).standard_normal((rows, columns)), size * FINE / 2.5, mode="wrap")
        return n / n.std()
    # The old tile's own lumps in the middle, going over into new ones among the trees.
    far, old = lumps(nz, nx, seed + 1000), lumps(int(D0 * FINE), int(W0 * FINE), seed)
    a, b = (nz - old.shape[0]) // 2, (nx - old.shape[1]) // 2
    k = np.minimum(1 - smooth(W0 / 2 - 14, W0 / 2 - 2, np.abs(gx)), 1 - smooth(D0 / 2 - 14, D0 / 2 - 2, np.abs(gz)))
    mixed = np.pad(old, ((a, a), (b, b))) * k + far * (1 - k)
    return mixed / np.sqrt(k**2 + (1 - k) ** 2)


# Distance to the road's middle, outside it positive.
paint = Image.new("L", (nx, nz))
ImageDraw.Draw(paint).polygon([((x + W / 2) * FINE, (z + D / 2) * FINE) for x, z in line], fill=1)
inside = np.asarray(paint) > 0
from_road = np.where(inside, -ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside)) / FINE

POND = (-17.0, 8.5, 13.5, 8.0)
TREE = (8.5, 8.0)
# A ridge along the park, with a gap to walk through: from either side of the oval the other is out of sight.
RIDGE = np.array([(-34, -7, 1.6), (-26, -9.5, 2.9), (-16, -10.5, 3.3), (-8.5, -9.5, 2.4), (-4.5, -8.5, 0.5), (0, -8.0, 2.5), (9, -8.0, 3.9), (19, -7.0, 3.6), (28, -4.5, 2.3), (35, -1.5, 0.9)])
px, pz, pa, pb = POND
wobble = 1 + 0.09 * np.sin(3 * np.arctan2(gz - pz, gx - px) + 0.6) + 0.05 * np.sin(5 * np.arctan2(gz - pz, gx - px))
pond = np.hypot((gx - px) / pa, (gz - pz) / pb) / wobble
spine = np.stack([np.interp(np.linspace(0, len(RIDGE) - 1, 160), np.arange(len(RIDGE)), RIDGE[:, k]) for k in range(3)], -1)
spine = np.stack([ndimage.gaussian_filter1d(spine[:, k], 5, mode="nearest") for k in range(3)], -1)
PARK = (slice(int((D / 2 - 56) * FINE), int((D / 2 + 56) * FINE)), slice(int((W / 2 - 70) * FINE), int((W / 2 + 70) * FINE)))
"""All there is of the hill and of the sleds' troughs lies within this."""
hill = np.zeros_like(gx)  # blurred below: the gap must not be a cliff
for x, z, tall in spine:
    # Steeper toward the pond, a long run-out for sleds on the other side.
    wide = np.where(gz[PARK] > z, 5.2, 7.5)
    hill[PARK] = np.maximum(hill[PARK], tall * np.exp(-(((gx[PARK] - x) / 5.0) ** 2 + ((gz[PARK] - z) / wide) ** 2)))
hill = ndimage.gaussian_filter(hill, 1.8 * FINE)

height = 0.16 * noise(26, 1) + 0.06 * noise(9, 2)
off = np.abs(from_road)
height *= smooth(ROAD, ROAD + 12, off)
rise = np.zeros_like(height)
near = np.full_like(height, 1e9)
for lot in lots:
    d = np.hypot(gx - lot["x"], gz - lot["z"])
    rise = np.where(d < near, lot["rise"], rise)
    near = np.minimum(near, d)
rise = ndimage.gaussian_filter(rise, 5 * FINE, mode="wrap")
height += np.where(from_road > 0, rise * smooth(ROAD + 1, SETBACK - 2, from_road), 0)
height += np.where(from_road > 0, 1.1 * smooth(34, 60, from_road) * (0.6 + 0.4 * np.tanh(noise(18, 3))), 0)
inner = smooth(ROAD + 0.5, ROAD + 9, -from_road)
height += inner * (0.3 + hill)
ICE = -0.7
shore = smooth(1.0, 1.75, pond)
height = ICE * (1 - shore) + height * shore
height = np.where(pond > 1.0, height + 0.3 * np.exp(-(((pond - 1.1) / 0.055) ** 2)) * (0.8 + 0.4 * np.clip(noise(1.6, 5), -1, 1)), height)

# Level ground under each house, and a slab for its driveway.
drive = np.zeros_like(height)
cleared = Cleared(height.shape)
_old = np.zeros_like(height)
"""The walks as they were until round five: what lies under the lawns keeps its places by them."""
_steps_at = np.zeros_like(height)
"""Just before each door, where nothing grew and nobody lets snow pile up."""
"""Walks and drives as somebody has shovelled them, or not: tools/walks.py."""
_lumps = noise(0.9, 61)
for lot in lots:
    c, s = np.cos(lot["yaw"]), np.sin(lot["yaw"])
    dx, dz = gx - lot["x"], gz - lot["z"]
    lx, lz = dx * c - dz * s, dx * s + dz * c
    i, j = int((lot["z"] + D / 2) * FINE), int((lot["x"] + W / 2) * FINE)
    lot["y"] = level = float(height[i, j])
    pad = smooth(8.0, 0.0, np.hypot(np.maximum(np.abs(lx) - 9.5, 0), np.maximum(np.maximum(-10.5 - lz, lz - 1.0), 0)))
    height = height * (1 - pad) + level * pad
    end = SETBACK - ROAD + 1.0
    side = np.abs(lx - lot["drive"]) - lot["wide"] / 2
    d = smooth(0.35, -0.1, side) * (lz > -2) * smooth(end + 1.2, end, lz)
    lot["driven"] = lot["name"] not in ("dark", "couple", "grandmother")
    drive = np.maximum(drive, d * (1.0 if lot["driven"] else 0.0))
    if lot["name"] not in ("dark", "party"):
        path = np.maximum(np.abs(lz - 2.0) - 0.55, np.maximum(-lx if lot["drive"] > 0 else lx, np.abs(lx) - abs(lot["drive"])))
        _old = np.maximum(_old, smooth(0.3, 0.0, np.minimum(path, np.maximum(np.abs(lx) - 0.6, np.maximum(-lz, lz - 2.5)))))
    _steps_at = np.maximum(_steps_at, smooth(2.6, 1.7, np.hypot(lx, 0.8 * (lz - 2.4))))
    n = int(17 * FINE)
    near_ = (slice(max(0, i - n), i + n), slice(max(0, j - n), j + n))
    cleared.lay(lot, lambda x, z, o=lot: place(o["x"], o["z"], o["yaw"], x, z), lx[near_], lz[near_], near_, _lumps[near_], smooth(0.9, 1.7, lz[near_]) * (1 - drive[near_]))
walk = cleared.low
# The machine that cleared the grandmother's walk came from next door, and went home again.
_from, _to = (next(o for o in lots if o["name"] == n) for n in ("grandmother", "den"))
_in = lambda o, x, z: place(o["x"], o["z"], o["yaw"], x, z)
for _k, _fill in ((0, 0.55), (1, 0.42)):
    _way = [_in(_from, -0.3 + 0.6 * _k, 11.6), *(at(float(u), ROAD - 0.75 - 0.5 * _k)[:2] for u in np.linspace(_from["u"] + 3.5 / length, _to["u"] - 6.0 / length, 14)), _in(_to, 3.0 + 0.25 * _k, 11.2), _in(_to, 3.0, 4.2)]
    tyres(cleared, _way, 0.27, _fill, np.random.default_rng(31 + _k))

# From the children's lawn over the road, round the pond and through the gap to the hill: one pulls, one walks beside (src/world/tracks.ts has the feet).
SLED_WAY = [_in(next(o for o in lots if o["name"] == "kids"), *q) for q in ((6.2, 5.2), (6.6, 9.0), (6.0, 13.2))] + [(-47.5, 12.5), (-37.5, 1.2), (-27.0, -2.6), (-14.0, -3.4), (-6.6, -4.4), (-4.7, -8.6), (-3.6, -13.6), (2.6, -14.2), (7.2, -12.2), (8.8, -10.3)]
sledge(cleared, SLED_WAY, 0.86, np.random.default_rng(77))

# A workshop and a shelter want level ground too.
_w = next(o for o in lots if o["name"] == "grandmother")


def beside(x: float, z: float, metres: float, off: float) -> tuple[float, float, float]:
    """A place `metres` further round than whatever stands at x, z on the kerb, `off` outside the road's middle."""
    return at(float(np.hypot(line[:, 0] - x, line[:, 1] - z).argmin()) / N + metres / length, off)


SHELTER = beside(55.2, 24.7, 5.0, ROAD + 2.4)
YARD_LEVEL = [(*place(_w["x"], _w["z"], _w["yaw"], -14.4, -4.3), 3.0), (*SHELTER[:2], 1.5)]
# Level ground under whatever was built on it, blending into the slope round it.
for x, z, r in ((*TREE, 2.7), (-35.5, 5.5, 2.6), (21.0, -20.5, 1.6), (38.5, 12.5, 0.7), (-18.5, 18.9, 1.0), (-1.2, 14.2, 1.0), *YARD_LEVEL):
    i, j = int((z + D / 2) * FINE), int((x + W / 2) * FINE)
    level = float(height[i - 6 : i + 7, j - 6 : j + 7].mean())
    pad = smooth(r + 2.6, r, np.hypot(gx - x, gz - z))
    height = height * (1 - pad) + level * pad

# A car stands level, and has pressed the snow under it.
for lot in lots:
    for asset, lx, lz, yaw in YARDS[lot["name"]]:
        if asset not in CARS:
            continue
        x, z = place(lot["x"], lot["z"], lot["yaw"], lx, lz)
        a = lot["yaw"] + yaw
        dx, dz = gx - x, gz - z
        u, v = np.abs(dx * np.cos(a) - dz * np.sin(a)), np.abs(dx * np.sin(a) + dz * np.cos(a))
        i, j = int((z + D / 2) * FINE), int((x + W / 2) * FINE)
        level = float(height[i - 8 : i + 9, j - 8 : j + 9].mean())
        pad = smooth(1.4, 0.0, np.hypot(np.maximum(u - 0.95, 0), np.maximum(v - 2.4, 0)))
        height = height * (1 - pad) + level * pad

# Banks the plough threw up, broken where driveways come out.
bank = 0.32 * np.exp(-(((off - ROAD - 0.55) / 0.42) ** 2)) * (0.75 + 0.35 * np.clip(noise(2.2, 4), -1.5, 1.5)) * (1 - drive) * (1 - walk)
height = height + bank
# Snow taken away: driveways and paths lie lower than the lawn.
# The cut itself is a list of strokes; here only what a cell of 25 cm can say.
height += cleared.bank * smooth(ROAD + 0.6, ROAD + 1.4, off) - 0.085 * drive * smooth(ROAD, ROAD + 1, off) - 0.08 * walk * (1 - drive)

# Where sleds have gone down the back of the hill all afternoon: two shallow troughs, pressed, that part halfway.
SLED = [[(9.0, -8.6), (8.1, -11.5), (6.6, -15.0), (5.6, -18.5), (5.9, -21.5)], [(9.3, -8.8), (10.6, -12.0), (13.0, -15.0), (15.2, -17.3)]]
sled = np.zeros_like(height)
for run in SLED:
    q = even(np.array([*run, *run[::-1]]), 160)[:80]
    d = np.min([np.hypot(gx[PARK] - x, gz[PARK] - z) for x, z in q], 0)
    sled[PARK] = np.maximum(sled[PARK], smooth(0.42, 0.12, d))
    height[PARK] += 0.035 * np.exp(-(((d - 0.5) / 0.13) ** 2))
height -= 0.10 * sled

# What lies on the ground: red how trodden (0 fresh, 1 the road's packed snow), green ice, blue how deep fresh snow is (1 is 16 cm).
packed = np.maximum(smooth(ROAD + 0.35, ROAD - 0.3, off), np.maximum(np.maximum(0.8 * drive, cleared.trodden), 0.7 * sled))
swept = smooth(1.02, 0.9, np.hypot((gx - px + 1.5) / (pa * 0.8), (gz - pz) / (pb * 0.8)) / wobble + 0.03 * noise(1.5, 6))
deep = np.clip(1 - 0.85 * packed, 0, 1)
# The plough scraped down to ice and grit, with an edge one could trip over.
height -= 0.05 * smooth(ROAD + 0.2, ROAD - 0.25, off)
kind = np.stack([packed, swept, deep * (1 - swept)], -1)

# Snow blown against the walls, uneven, thin where doors and drives are kept clear.
wall = Image.new("L", (nx * 2, nz * 2))
for lot in lots:
    kit = ROOT / f"out/kit/{lot['name']}.json"
    # A house one can walk into has its walls in its inside; there the snow is kept out of its rooms by filling its whole outline.
    inner = ROOT / f"out/kit/{lot['name']}_in.json"
    walls_ = json.loads(kit.read_text())["solids"] if kit.exists() else []
    if inner.exists() and (flat_ := np.array([q for s in json.loads(inner.read_text())["solids"] for q in s.get("poly", [])])).size:
        (x0, y0), (x1, y1) = flat_.min(0), flat_.max(0)
        walls_ = [*walls_, {"poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "top": 9}]
    for s in walls_:
        if "poly" in s and s.get("top", 9) > 2.5:
            ImageDraw.Draw(wall).polygon([tuple((v + o) * FINE * 2 for v, o in zip(place(lot["x"], lot["z"], lot["yaw"], q[0], -q[1]), (W / 2, D / 2))) for q in s["poly"]], fill=1)
gap = ndimage.distance_transform_edt(np.asarray(wall) == 0)[::2, ::2] / FINE / 2
height += 0.2 * np.exp(-((gap / 0.5) ** 2)) * np.clip(0.65 + 0.4 * noise(3.0, 8), 0.1, 1.4) * (1 - drive) * (1 - 0.8 * walk) * (1 - 0.5 * _steps_at) * (gap > 0)

# No lawn is a sheet. The wind lays snow in low drifts across its way, steeper in the lee; and under it lie the things of last summer: a flower bed's edge, a hose, a stump, clumps of grass.
# Its own generator, so that nothing after it moves.
lawn = smooth(ROAD + 1.2, ROAD + 2.4, off) * smooth(0.7, 2.2, gap) * (1 - drive) * smooth(1.02, 1.2, pond)
_was = lawn * (1 - _old) * (1 - np.maximum(smooth(ROAD + 0.35, ROAD - 0.3, off), 0.7 * sled)) * np.where(_old > 0, 1 - 0.6 * _old, 1)
lawn = lawn * (1 - walk) * (1 - packed) * (1 - 0.85 * _steps_at)
_bend = 0.9 * noise(9, 41) + 0.35 * noise(3.5, 42)


def drifts(metres: float, seed: int) -> np.ndarray:
    """Rows of low drifts so many metres apart, broken and wandering; whole numbers of them to the tile either way, or its seam would show."""
    turns = 2 * np.pi * (round(0.81 * W / metres) * gx / W - round(0.58 * D / metres) * gz / D)
    return (np.sin(turns + 2.1 * _bend) + 0.35 * np.sin(2 * (turns + 2.1 * _bend) + 0.9)) * np.clip(0.55 + 0.6 * noise(7, seed), 0, 1.6)


height += lawn * (0.030 * drifts(3.6, 43) + 0.013 * drifts(1.5, 44) + 0.022 * noise(1.9, 45))
_low = np.random.default_rng(4242)
for _n in range(330):
    # The first 210 where they always were, the rest in what came round it.
    x, z = (_low.uniform(-W0 / 2, W0 / 2), _low.uniform(-D0 / 2, D0 / 2)) if _n < 210 else (_low.uniform(-W / 2, W / 2), _low.uniform(-D / 2, D / 2))
    if _n >= 210 and abs(x) < W0 / 2 and abs(z) < D0 / 2:
        continue
    i, j = int((z + D / 2) * FINE) % nz, int((x + W / 2) * FINE) % nx
    if _was[i, j] < 0.6:
        continue
    r, long, turn, tall = _low.uniform(0.16, 0.42), _low.uniform(1, 2.6), _low.uniform(0, np.pi), _low.uniform(0.05, 0.15)
    # Only the cells round it: past six of its radii there is nothing left of it.
    n = min(int(6 * r * long * FINE) + 2, min(nx, nz) // 2 - 1)
    ii, jj = np.ix_(np.arange(i - n, i + n + 1), np.arange(j - n, j + n + 1))
    dx, dz = (jj + 0.5) / FINE - W / 2 - x, (ii + 0.5) / FINE - D / 2 - z
    u, v = (dx * np.cos(turn) + dz * np.sin(turn)) / long, -dx * np.sin(turn) + dz * np.cos(turn)
    here = (ii % nz, jj % nx)
    height[here] += lawn[here] * tall * np.exp(-((np.hypot(u, v) / r) ** 1.7))

# --- Things. Everything named here is an asset in out/kit, or a tree.
things: list[dict] = []


def put(asset: str, x: float, z: float, yaw: float = 0.0, scale: float = 1.0, **more: object) -> None:
    things.append({"asset": asset, "x": round(x, 3), "z": round(z, 3), "yaw": round(yaw, 4), "scale": round(scale, 3), **more})


def height_at(x: float, z: float) -> float:
    return float(height[int((z % D + D / 2) % D * FINE) % nz, int((x + W / 2) % W * FINE) % nx])


def lot_put(lot: dict, asset: str, lx: float, lz: float, yaw: float = 0.0, scale: float = 1.0, **more: object) -> None:
    x, z = place(lot["x"], lot["z"], lot["yaw"], lx, lz)
    put(asset, x, z, lot["yaw"] + yaw, scale, lot=lot["name"], **more)


by = {lot["name"]: lot for lot in lots}
for lot in lots:
    way = 1 if lot["drive"] > 0 else -1
    lot_put(lot, "mailbox_full" if lot["name"] == "dark" else "mailbox_brick" if lot["type"] in ("colonial-brick", "ranch-brick", "front-gable") else "mailbox", lot["drive"] + way * (lot["wide"] / 2 + 0.7), SETBACK - ROAD - 0.75)

for name, yard in YARDS.items():
    for asset, lx, lz, yaw in yard:
        lot_put(by[name], asset, lx, lz, yaw)

# Sodium lamps, few and far between: islands in the blue. Between lots, on the outside of the road.
lamps = []
for u in (0.075, 0.268, 0.455, 0.632, 0.83):
    k = min(range(len(us)), key=lambda i: abs((us[i] + us[(i + 1) % len(us)] + (i == len(us) - 1)) / 2 - u))
    mid = (us[k] + us[(k + 1) % len(us)] + (k == len(us) - 1)) / 2
    x, z, yaw = at(mid, ROAD + 1.3)
    put("streetlamp", x, z, yaw)
    lamps.append({"x": x, "z": z, "yaw": yaw})

put("great_spruce", *TREE)
put("train", *TREE)
put("hut", -35.5, 5.5, 1.35)
put("bench_skates", -18.5, 18.9, float(np.pi) + 0.12)
put("bench_log", -1.2, 14.2, -2.3)
put("swings", 21.0, -20.5, 0.35)
put("sled_wood", 9.5, -9.6, 0.4)
put("payphone", 38.5, 12.5, -1.1)
put("snowman_watching", 24.5, 17.0, -1.9)
put("hydrant", *at(0.36, ROAD + 1.1)[:2], at(0.36, 0)[2])
put("hydrant", *at(0.9, ROAD + 1.1)[:2], at(0.9, 0)[2])

# Things found by looking: at the end of the list, so that what is before keeps its number.
for name, asset, lx, lz, yaw in (("den", "bicycle", 10.4, -1.2, 1.7), ("couple", "firewood", -9.3, -1.0, -1.57), ("grandmother", "firewood", 9.8, -2.0, 1.57), ("grandmother", "paper_bag", 5.7, 11.0, 0.5), ("show", "trashcan", 9.6, -1.5, 0.2),
                                 ("party", "trashcan", 3.0, 0.9, 1.0), ("party", "trashcan", 3.7, 1.0, 0.3), ("dinner", "trashcan", 8.7, -2.2, 0.6), ("kids", "trashcan", 9.7, -3.0, 0.1), ("ladder", "firewood", 9.6, -3.4, 1.57)):
    lot_put(by[name], asset, lx, lz, yaw)

# Trees: kept off houses, drives, the road, the pond and one another. Woods fill whatever the neighborhood leaves.
taken = [(t["x"], t["z"], {"streetlamp": 2.0, "hut": 5.0, "great_spruce": 9.0, "swings": 4.0}.get(t["asset"], 1.8)) for t in things]
trees: list[dict] = []
CELL = 8.0
shelf: dict[tuple[int, int], list[tuple[float, float, float]]] = {}


def take(x: float, z: float, r: float) -> None:
    """No two of these reach further than 16 m together: two squares either way."""
    shelf.setdefault((int((x + W / 2) // CELL) % int(W / CELL), int((z + D / 2) // CELL) % int(D / CELL)), []).append((x, z, r))


for spot in taken:
    take(*spot)


def free(x: float, z: float, r: float) -> bool:
    for lot in lots:
        c, s = math.cos(lot["yaw"]), math.sin(lot["yaw"])
        dx, dz = x - lot["x"], z - lot["z"]
        lx, lz = dx * c - dz * s, dx * s + dz * c
        if abs(lx) < 11 + r and -12 - r < lz < 1.5 + r * 0.6 or abs(lx - lot["drive"]) < lot["wide"] / 2 + 0.6 + r * 0.4 and -1 < lz < SETBACK:
            return False
    o = from_road[int((z % D + D / 2) % D * FINE) % nz, int((x + W / 2) % W * FINE) % nx]
    if abs(o) < ROAD + 1.4:
        return False
    # The gap in the ridge, and the slope below it, stay open.
    if abs(x + 4.5) < 2.2 + r * 0.5 and -24 < z < 2:
        return False
    if np.hypot((x - px) / (pa + 2.5), (z - pz) / (pb + 2.5)) < 1.1:
        return False
    # Looked up by squares of ground, or every new tree would ask all others.
    i, j = int((x + W / 2) // CELL), int((z + D / 2) // CELL)
    for a in range(-2, 3):
        for b in range(-2, 3):
            for tx, tz, tr in shelf.get(((i + a) % int(W / CELL), (j + b) % int(D / CELL)), ()):
                ax, az = abs(tx - x), abs(tz - z)
                if math.hypot(min(ax, W - ax), min(az, D - az)) < tr + r:
                    return False
    return True


def grow(kind_: str, x: float, z: float, r: float, scale: float, where: str) -> bool:
    if not free(x, z, r):
        return False
    take(x, z, r)
    trees.append({"kind": kind_, "x": round(x, 2), "z": round(z, 2), "yaw": round(float(rng.uniform(0, 6.28)), 3), "scale": round(scale, 3), "where": where})
    return True


for _ in range(400):  # Old maples along the street.
    if sum(t["where"] == "street" for t in trees) >= 13:
        break
    x, z, _yaw = at(rng.uniform(), ROAD + rng.uniform(2.2, 3.4))
    grow(f"maple_{rng.integers(1, 5)}", x, z, 5.5, rng.uniform(0.95, 1.2), "street")
for _ in range(900):
    if sum(t["where"] == "yard" for t in trees) >= 34:
        break
    x, z, _yaw = at(rng.uniform(), SETBACK + rng.uniform(-9, 24))
    sort = rng.choice(["maple", "spruce", "spruce", "birch"])
    grow(f"{sort}_{rng.integers(1, 5 if sort != 'birch' else 3)}", x, z, 3.6, rng.uniform(0.5, 1.0), "yard")
for k in range(400):  # Spruces along the ridge.
    if sum(t["where"] == "ridge" for t in trees) >= 13:
        break
    x, z, _tall = spine[rng.integers(4, 156)]
    grow(f"spruce_{rng.integers(1, 5)}", x + rng.uniform(-1.5, 1.5), z + rng.uniform(-2.2, 1.6), 1.9, rng.uniform(0.65, 1.05), "ridge")
for _ in range(400):
    if sum(t["where"] == "park" for t in trees) >= 11:
        break
    x, z = rng.uniform(-50, 50), rng.uniform(-30, 30)
    if from_road[int((z + D / 2) * FINE), int((x + W / 2) * FINE)] < -ROAD - 4:
        sort = rng.choice(["maple", "spruce", "birch"])
        grow(f"{sort}_{rng.integers(1, 5 if sort != 'birch' else 3)}", x, z, 5.0, rng.uniform(0.7, 1.15), "park")
for _ in range(9000):
    x, z = rng.uniform(-W0 / 2, W0 / 2), rng.uniform(-D0 / 2, D0 / 2)
    o = from_road[int((z + D / 2) * FINE) % nz, int((x + W / 2) * FINE) % nx]
    # Thin at the gardens' ends, thick farther in, with a wandering way left open through it here and there.
    if o < 33 or rng.uniform() > smooth(32, 42, np.float64(o)):
        continue
    sort = rng.choice(["maple", "spruce", "spruce", "birch", "snag"], p=[0.3, 0.3, 0.2, 0.08, 0.12])
    grow(f"{sort}_{rng.integers(1, {'maple': 5, 'spruce': 5}.get(sort, 3))}", x, z, rng.uniform(1.5, 2.6), rng.uniform(0.7, 1.35), "woods")
# The heart of the woods, that came with round four: older, darker, more spruces, and between them young ones with boughs to the ground, so that from its middle no lit window is seen on either side.
rng = np.random.default_rng(2612)
for _ in range(16000):
    x, z = rng.uniform(-W / 2, W / 2), rng.uniform(-D / 2, D / 2)
    if abs(x) < W0 / 2 - 6 and abs(z) < D0 / 2 - 6:
        continue
    sort = rng.choice(["spruce", "maple", "birch", "snag"], p=[0.62, 0.22, 0.05, 0.11])
    young = sort == "spruce" and rng.uniform() < 0.45
    grow(f"{sort}_{rng.integers(1, {'maple': 5, 'spruce': 5}.get(sort, 3))}", x, z, rng.uniform(1.0, 1.4) if young else rng.uniform(1.4, 2.3), rng.uniform(0.36, 0.6) if young else rng.uniform(0.85, 1.45), "woods")

# Two ways through the woods, as someone before you found them. Whatever grew in them is taken out, so that all other trees keep their places.
# They wind, so that one never looks along a whole one.
TRAILS = [[(86, 6), (100, 9), (114, 3), (126, -5), (138, -8), (150, 0), (160, 11), (171, 14), (183, 6), (196, -3), (208, 1), (220, 9), (230, 5)],
          [(-20, 82), (-15, 94), (-22, 106), (-33, 116), (-35, 128), (-24, 139), (-11, 147), (-8, 158), (-17, 169), (-27, 180), (-23, 193), (-17, 204)]]


_steps = np.array([[ax + (bx - ax) * u, az + (bz - az) * u] for trail in TRAILS for (ax, az), (bx, bz) in pairwise(trail) for u in np.linspace(0, 1, 12)])


def off_trail(t: dict) -> bool:
    dx, dz = np.abs(_steps[:, 0] - t["x"]) % W, np.abs(_steps[:, 1] - t["z"]) % D
    return bool(np.hypot(np.minimum(dx, W - dx), np.minimum(dz, D - dz)).min() >= (1.0 + 1.5 * t["scale"] if "spruce" in t["kind"] else 1.3))


LITTLE = (-157.0, -6.0)
"""A small spruce in the heart of the woods that somebody hung with lights, thirteen metres off the way: a glow between the trunks, for whoever leaves it."""
round_little = lambda t: math.hypot((t["x"] - LITTLE[0] + W / 2) % W - W / 2, (t["z"] - LITTLE[1] + D / 2) % D - D / 2)
trees = [t for t in trees if off_trail(t) and round_little(t) > (3.0 if "spruce" in t["kind"] else 2.4)]
# In the woods maples stand close and go up for the light; the broad ones are for the open. A few old oaks where there is room. (A generator of its own: nothing else moves.)
wood = np.random.default_rng(5)
for t in trees:
    if t["kind"].startswith("maple"):
        if t["where"] == "woods":
            t["kind"] = str(wood.choice(["maple_tall", "maple_lean", "maple_twin", "maple_2", "maple_4"], p=[0.34, 0.14, 0.16, 0.16, 0.20]))
        elif (round(t["x"]), round(t["z"])) in ((10, -17), (-47, 9), (81, 47), (-97, 4)):
            t["kind"] = "oak_1"

# Moved a little since: tools/stands.py found them in steps, walls, bushes and one another. After the trees, for these grew round where the things stood before. House, asset, which of them, and by how much in the lot's own metres.
for name, asset, k_, dx_, dz_ in (("show", "figure_candle", 0, -0.2, 0.15), ("show", "figure_candle", 1, 0.25, 0.15), ("show", "figure_deer", 1, 0.4, 0.25), ("party", "cooler", 0, 0.45, 0), ("party", "trashcan", 0, 0.35, 0.35),
                                  ("party", "trashcan", 1, 0.65, 0.2), ("kids", "trashcan", 0, 0.25, 0), ("couple", "firewood", 0, -0.35, 0), ("ladder", "firewood", 0, 0.3, 0), ("ladder", "lightbox", 0, 0.3, 0.15), ("dark", "newspapers", 0, -0.35, 0.3)):
    t = [t for t in things if t["asset"] == asset and t.get("lot") == name][k_]
    lot = by[name]
    ox, oz = place(0, 0, lot["yaw"], dx_, dz_)
    t["x"], t["z"] = round(t["x"] + ox, 3), round(t["z"] + oz, 3)

# What somebody put down a minute ago. After the trees, so that these all keep their places. A name ending in _step, _porch or _line is built in its house's axes and goes to 0, -0.5.
for name, asset, lx, lz, yaw in (
    ("show", "show_chair", -0.9, 3.9, -0.3), ("show", "figure_boxes", 7.9, 1.25, 0.0), ("couple", "couple_step", 0, -0.5, 0), ("icicles", "icicles_step", 0, -0.5, 0), ("candles", "candles_porch", 0, -0.5, 0),
    ("kids", "kids_treat", 2.3, 3.4, 0.25), ("kids", "tricycle", -2.6, 4.2, 0.9), ("blue", "blue_step", 0, -0.5, 0), ("blue", "shovel_left", 3.0, 2.2, 0.1), ("engineer", "engineer_signal", 9.3, 3.2, 0.12),
    ("party", "party_step", 0, -0.5, 0), ("grandmother", "grandmother_line", 0, -0.5, 0), ("grandmother", "workshop", -14.4, -2.0, 0.12), ("den", "den_step", 0, -0.5, 0), ("dinner", "dinner_step", 0, -0.5, 0),
    ("ladder", "tripod_stool", -1.9, 6.2, -2.85), ("den", "trash_bags", 1.0, 9.2, 0.1),
):
    lot_put(by[name], asset, lx, lz, yaw)
# What breaks a lawn: grass that stands through the snow, leaves that blew off late, the edge of a bed, a toy nobody missed.
for name, asset, lx, lz, yaw, scale in (
    ("grandmother", "lawn_border", -3.98, 1.75, 0.02, 1), ("grandmother", "lawn_border", -2.3, 1.4, 0.03, 1), ("couple", "lawn_border", 2.25, 1.5, 0, 1), ("couple", "lawn_border", 3.92, 1.45, -0.03, 1), ("den", "lawn_toy", -2.4, 7.4, 0.7, 1),
    ("ladder", "lawn_tuft", -6.4, 9.3, 0.3, 1.1), ("ladder", "lawn_tuft", -6.9, 9.0, 1.9, 0.8), ("ladder", "lawn_tuft", 1.4, 8.6, 2.2, 0.9), ("show", "lawn_tuft", 0.5, 8.4, 1.0, 1), ("show", "lawn_tuft", 0.9, 8.8, 2.4, 0.75),
    ("kids", "lawn_tuft", 7.8, 8.2, 0.4, 1.1), ("dark", "lawn_tuft", -3.1, 6.4, 0.2, 1.25), ("dark", "lawn_tuft", -3.8, 6.0, 1.4, 1), ("dark", "lawn_tuft", 1.6, 7.6, 2.7, 1.15), ("dark", "lawn_tuft", 2.1, 7.1, 0.9, 0.85), ("dark", "lawn_leaves", 1.2, 1.9, 0.4, 1),
    ("blue", "lawn_tuft", -5.0, 7.4, 0.6, 1), ("candles", "lawn_tuft", -5.6, 8.8, 1.2, 0.95), ("party", "lawn_tuft", 2.2, 8.4, 2.0, 1), ("dinner", "lawn_tuft", 4.6, 8.2, 0.1, 1.05), ("icicles", "lawn_leaves", -2.4, 7.0, 1.3, 1)):
    lot_put(by[name], asset, lx, lz, yaw, scale)
for k_, t_ in enumerate([t for t in trees if t["where"] == "street" and t["kind"].startswith(("maple", "oak"))][:9]):
    put("lawn_leaves", t_["x"] + 1.3 * float(np.cos(k_ * 2.4)), t_["z"] + 1.3 * float(np.sin(k_ * 2.4)), k_ * 1.1, 0.9 + 0.05 * (k_ % 4))
for name in ("ladder", "kids", "engineer", "dinner"):
    lot, way = by[name], 1 if by[name]["drive"] > 0 else -1
    lot_put(lot, "news_tube", lot["drive"] + way * (lot["wide"] / 2 + (1.62 if lot["type"] in ("colonial-brick", "ranch-brick", "front-gable") else 1.28)), SETBACK - ROAD - 0.72, 0.06 * way)
put("bus_shelter", *SHELTER)
put("cat_notice", *beside(4.8, 38.7, 1.9, ROAD + 1.6))
_x, _z, _yaw = beside(-41.0, 35.0, -8.0, -ROAD - 1.8)
put("noticeboard", _x, _z, _yaw + float(np.pi))
put("sled_plastic", 15.6, -17.8, 0.76)
put("little_spruce", *LITTLE, 2.2)
# What belongs to the ways to the doors (tools/walks.py, tools/props/fronts.py).
lot_put(by["den"], "snow_blower", 3.05, 3.5, 3.05)
lot_put(by["couple"], "dustpan_left", 0.38, 3.95, 0.25)
_bags = np.random.default_rng(12)
for _k in range(11):  # Eleven, and ten of them burn: ten plates, eleven chairs.
    _side = 1 if _k % 2 else -1
    lot_put(by["dinner"], "paper_light_out" if _k == 7 else ("paper_light", "paper_light_b")[_k // 2 % 2], _side * (1.02 + float(_bags.uniform(-0.05, 0.05))), 3.1 + 0.82 * _k + (0.55 if 3.4 < 3.1 + 0.82 * _k < 4.8 and _side < 0 else 0), float(_bags.uniform(-0.3, 0.3)))
for _x, _z, _yaw in ((-6.0, 5.0, 0.2), (2.2, 5.2, -0.15)):
    lot_put(by["icicles"], "tree_lead", _x, _z, _yaw)
for _x, _z in ((-3.72, 5.4), (-3.72, 10.6), (-9.48, 5.4), (-9.48, 10.6)):
    lot_put(by["engineer"], "drive_rod", _x, _z, 0.0)
# Behind the houses: tools/backs/*.json, {"things": [[house, asset, x, z, yaw, scale?], ...]} in the lot's own metres, x as in tools/houses, z out from the front, so that what lies behind is below -8.
for file in sorted((ROOT / "tools/backs").glob("*.json")):
    for name, asset, *where in json.loads(file.read_text()).get("things", []):
        lot_put(by[name], asset, *where)
# And who has walked there tonight: the page lays the feet (src/world/tracks.ts).
prints = [{"lot": file.stem, "way": [[round(v, 3) for v in _in(by[file.stem], *q)] for q in w["way"]], "size": w.get("size", 1.0), "ends": w.get("ends", "")}
          for file in sorted((ROOT / "tools/backs").glob("*.json")) for w in json.loads(file.read_text()).get("prints", [])]


def heap(x: float, z: float, r: float, tall: float) -> None:
    """Snow drifted up against something: the ground itself, higher on one side."""
    n = int((r * 2.6) * FINE) + 1
    ci, cj = int((z + D / 2) * FINE), int((x + W / 2) * FINE)
    ii, jj = np.mgrid[ci - n : ci + n + 1, cj - n : cj + n + 1]
    dx, dz = (jj + 0.5) / FINE - W / 2 - x, (ii + 0.5) / FINE - D / 2 - z
    lee = 1 + 0.35 * (dx * 0.8 - dz * 0.6) / np.maximum(np.hypot(dx, dz), 0.2)
    height[ii % nz, jj % nx] += tall * lee * np.exp(-((np.hypot(dx, dz) / r) ** 2))


FOOT = {"maple": (0.95, 0.34), "birch": (0.6, 0.2), "snag": (0.6, 0.22), "spruce": (1.0, 0.2), "oak": (0.95, 0.34)}
stand = {id(t): height_at(t["x"], t["z"]) for t in [*things, *trees]}
# On a slope a tree goes in as far as its lowest root, or that one would lie bare on the snow.
fall = {id(t): max(0.0, stand[id(t)] - min(height_at(t["x"] + 0.55 * t["scale"] * np.cos(a), t["z"] + 0.55 * t["scale"] * np.sin(a)) for a in np.arange(8) * np.pi / 4)) for t in trees}
for t in trees:
    r, tall = FOOT[t["kind"].split("_")[0]]
    heap(t["x"], t["z"], r * t["scale"], tall * t["scale"])
for t in things:
    if t["asset"] in ("mailbox", "mailbox_brick", "streetlamp", "hydrant", "birdbath", "payphone", "hoop", "bench_log", "bench_skates") or t["asset"].startswith(("snowman", "trashcan")):
        heap(t["x"], t["z"], 0.5, 0.13)
    elif t["asset"] == "little_spruce":
        heap(t["x"], t["z"], 0.7, 0.2)
    elif t["asset"] in ("figure_deer", "figure_cane", "figure_candle", "figure_santa", "figure_snowman", "figure_nativity"):
        heap(t["x"], t["z"], 0.6, 0.05)
for t in [*things, *trees]:
    # Trees stand a little into the snow, or the heaps at their feet lie on it like plates.
    t["y"] = round(stand[id(t)] - (0 if "kind" in t else cleared.cut(t["x"], t["z"])) - (0.2 * t["scale"] + 0.8 * fall[id(t)] if "kind" in t else 0.045 if t["asset"] in CARS else 0.2 if t["asset"] == "little_spruce" else 0), 3)
# What grows and lies under them: logs and brambles in the thick of it, brush in patches, dry weeds along the edge.
under = np.random.default_rng(77)
_t = np.array([[t["x"], t["z"], t["scale"], t["where"] == "woods", "spruce" in t["kind"]] for t in trees], float)
_trail = np.array([[ax + (bx - ax) * u, az + (bz - az) * u] for tr in TRAILS for (ax, az), (bx, bz) in pairwise(tr) for u in np.linspace(0, 1, 14)])
_things = np.array([[t["x"], t["z"]] for t in things])
_f = under.uniform(0, 6.28, 6)
_lie: list[tuple[float, float, float]] = []


def afar(xz: np.ndarray, x: float, z: float) -> np.ndarray:
    return np.hypot((xz[:, 0] - x + W / 2) % W - W / 2, (xz[:, 1] - z + D / 2) % D - D / 2)


for sorts, many, own, cloud, edge in ((["log_1"], 58, 1.9, 0.2, 0), (["bramble_1"], 190, 1.2, 0.6, 0), (["brush_1", "brush_2"], 470, 0.7, 0.5, 0), (["weeds_1", "weeds_2"], 400, 0.6, -0.6, 1)):
    done = 0
    for _ in range(90000):
        if done >= many:
            break
        x, z = under.uniform(-W / 2, W / 2), under.uniform(-D / 2, D / 2)
        u, v = (x + edge * 40) * 2 * np.pi / W, z * 2 * np.pi / D
        if under.uniform() > np.clip(0.5 + cloud * (np.sin(u * 3 + _f[0]) * np.sin(v * 2 + _f[1]) + 0.6 * np.sin(u * 7 + v * 5 + _f[2])), 0.04, 1):
            continue
        d = afar(_t, x, z)
        if (d[_t[:, 3] > 0] < 4.5).sum() < 2 - edge or (d < np.where(_t[:, 4] > 0, 1.7 * _t[:, 2], 0.5) + own * 0.5).any():
            continue
        if afar(_trail, x, z).min() < 0.7 + own or afar(_things, x, z).min() < 2 + own or (_lie and (afar(np.array(_lie), x, z) - np.array(_lie)[:, 2]).min() < own):
            continue
        s = float(under.uniform(0.75, 1.25))
        _lie.append((x, z, own))
        done += 1
        trees.append({"kind": str(under.choice(sorts)), "x": round(x, 2), "z": round(z, 2), "yaw": round(float(under.uniform(0, 6.28)), 3), "scale": round(s, 3), "where": "under", "y": round(height_at(x, z) - 0.2 * s, 3)})
# Rooms that lie lower than the snow outside: no ground runs through them. House, its own x from and to, y from and to, how deep (very, so that its edge falls straight down inside the wall and none of it leans into the room; and it begins behind the wall's inner face, for a triangle reaches a quarter of a metre further than its hole).
SUNKEN = [("den", -8.38, -3.35, 0.58, 4.2, 9)]
for name, x0, x1, y0, y1, deep in SUNKEN:
    o = next(v for v in lots if v["name"] == name)
    jj, ii = np.meshgrid(np.arange(nx), np.arange(nz))
    dx, dz = (jj + 0.5) / FINE - W / 2 - o["x"], (ii + 0.5) / FINE - D / 2 - o["z"]
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    u, v = dx * c - dz * s, -(dx * s + dz * c)
    height = np.where((u > x0) & (u < x1) & (v > y0) & (v < y1), o["y"] - deep, height)
for o in lots:
    for k_ in ("x", "z", "yaw", "u", "rise", "y"):
        o[k_] = round(o[k_], 4)

# What hangs and turns: "moves" of the same files, [house, asset, x, z, yaw, metres over the thing it belongs to], which is that yard's thing next to it.
hangs = []
for file in sorted((ROOT / "tools/backs").glob("*.json")):
    for name, asset, lx, lz, yaw, up in json.loads(file.read_text()).get("moves", []):
        x_, z_ = place(by[name]["x"], by[name]["z"], by[name]["yaw"], lx, lz)
        host = min((t for t in things if t.get("lot") == name and t["asset"].startswith("back_")), key=lambda t: float(np.hypot(t["x"] - x_, t["z"] - z_)))
        hangs.append({"asset": asset, "lot": name, "x": round(x_, 4), "y": round(host["y"] + up, 4), "z": round(z_, 4), "yaw": round(by[name]["yaw"] + yaw, 4)})
(ROOT / "plan").mkdir(exist_ok=True)
np.save(ROOT / "plan/ground.npy", height.astype(np.float32))
np.save(ROOT / "plan/kind.npy", (np.clip(kind, 0, 1) * 255).astype(np.uint8))
plan = {"tile": [W, D], "road": {"half": ROAD, "line": [[round(float(x), 3), round(float(z), 3)] for x, z in line[::8]]}, "pond": {"x": px, "z": pz, "a": pa, "b": pb, "y": ICE},
        "trails": TRAILS, "cleared": cleared.marks, "prints": [*prints, {"lot": "kids", "way": [[round(x + (0.5 if k % 2 else 0.62), 2), round(z + 0.5, 2)] for k, (x, z) in enumerate(SLED_WAY)], "size": 0.72, "ends": "stands"}], "lots": lots, "things": things, "hangs": hangs, "trees": trees}
(ROOT / "plan/plan.json").write_text(json.dumps(plan, indent=1))

# --- A drawing, to look at.
K = 6
shade = np.clip(0.5 + 0.9 * (np.roll(height, 1, 1) - np.roll(height, -1, 1)) * FINE + 0.06 * height, 0, 1)
rgb = np.stack([shade * 200 + 20, shade * 205 + 25, shade * 215 + 40], -1) * (1 - 0.35 * packed[..., None]) * (1 - 0.6 * swept[..., None])
img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((int(W * K), int(D * K)))
draw = ImageDraw.Draw(img)


def xy(x: float, z: float) -> tuple[float, float]:
    return (x + W / 2) * K, (z + D / 2) * K


for lot in lots:
    corners = [place(lot["x"], lot["z"], lot["yaw"], *c) for c in ((-8, 0), (8, 0), (8, -9), (-8, -9))]
    draw.polygon([xy(*c) for c in corners], fill=(150, 90, 70), outline=(60, 20, 20))
    draw.text(xy(*place(lot["x"], lot["z"], lot["yaw"], 0, -4.5)), lot["name"], fill="white", anchor="mm")
for t in trees:
    r = {"maple": 2.6, "spruce": 2.2, "birch": 1.6, "snag": 0.8, "oak": 3.4}.get(t["kind"].split("_")[0], 0.4) * t["scale"] * K
    X, Y = xy(t["x"], t["z"])
    draw.ellipse((X - r, Y - r, X + r, Y + r), outline=(30, 90, 50) if "spruce" in t["kind"] else (110, 80, 50), width=2)
for t in things:
    X, Y = xy(t["x"], t["z"])
    draw.ellipse((X - 4, Y - 4, X + 4, Y + 4), fill=(255, 150, 30) if t["asset"] == "streetlamp" else (200, 30, 60))
    if t.get("lot") is None:
        draw.text((X + 6, Y - 5), t["asset"], fill=(120, 0, 60))
(ROOT / "out").mkdir(exist_ok=True)
img.save(ROOT / "out/plan.png")
print(f"road {length:.0f} m, {len(lots)} lots {round_[-1] / len(lots):.1f} m apart, {len(things)} things, {len(trees)} trees "
      f"({sum(t['where'] == 'woods' for t in trees)} in the woods), heights {height.min():.2f} to {height.max():.2f}")
