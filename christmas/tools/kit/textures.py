# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow"]
# ///
"""Makes every texture the palette names, for Blender and for the page alike.

usage: uv run tools/kit/textures.py [NAME ...]     writes out/kit/tex/NAME_c.png (colour, sRGB) and NAME_n.png (relief: r and g the slope, b roughness)
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from palette import PALETTE

ROOT = Path(__file__).resolve().parents[2]
IN, OUT, N = ROOT / "out/assets/textures", ROOT / "out/kit/tex", 1024
SHEETS = ("prints", "snaps", "wares", "snaps2", "snaps3", "snaps4", "snaps5", "prints2", "wares2", "prints3", "snaps6", "wares3", "nineties")
"""Whole pictures, sixteen and more to a sheet: tools/kit/prints.py."""


def lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def noise(cells: float, seed: int, stretch: float = 1) -> np.ndarray:
    """Lumps, `cells` of them across the tile, repeating, spread of one."""
    r = np.random.default_rng(seed).standard_normal((N, N))
    s = N / cells / 3
    n = ndimage.gaussian_filter(r, (s, s * stretch), mode="wrap")
    return n / n.std()


def picture(folder: Path, *words: str) -> np.ndarray | None:
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in (".jpg", ".png") and any(w in f.name.lower() for w in words):
            im = Image.open(f)
            if im.mode.startswith("I"):
                im = Image.fromarray((np.asarray(im, np.float32) / 257).astype(np.uint8))
            return np.asarray(im.convert("RGB").resize((N, N), Image.LANCZOS), np.float32) / 255
    return None


def slope(h: np.ndarray, metres: float) -> np.ndarray:
    """Height in metres to a normal's x and y, 0 to 1, y up the picture."""
    k = N / metres / 2
    x, y = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * k, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    n = 1 / np.sqrt(x * x + y * y + 1)
    return np.stack([x * n, y * n], -1) * 0.5 + 0.5


def boards(metres: float, count: int, rough: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lap siding: each board leans out toward its lower edge and drops back under the one above. v runs up, so rows of the picture run down."""
    v = (1 - (np.arange(N) + 0.5) / N) * count % 1
    h = np.where(v < 0.045, v / 0.045, 1 - 0.8 * (v - 0.045) / 0.955) * 0.011
    shade = 1 - 0.55 * np.exp(-(((v - 0.985) / 0.035) ** 2)) - 0.25 * np.exp(-((v / 0.02) ** 2))
    grain = noise(9, 1, 16) * 0.00005 + noise(60, 2, 10) * 0.00003
    return shade[:, None] * (1 + 0.018 * noise(5, 3, 6)), h[:, None] + grain, rough + 0.05 * noise(4, 4)


def made(name: str, metres: float, rough: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brightness about 1, height in metres, roughness."""
    flat = np.ones((N, N))
    if name == "siding" or name == "siding_wide":
        return boards(metres, 8, rough)
    if name == "snow":
        h = 0.004 * noise(7, 5) + 0.0016 * noise(22, 6) + 0.0007 * noise(70, 7) + 0.00045 * noise(200, 8)
        return 1 + 0.02 * noise(9, 9) + 0.02 * noise(120, 10), h, flat * rough
    if name == "needles":
        h = 0.006 * noise(60, 11, 0.25) + 0.006 * noise(60, 12, 4)
        return np.clip(1 + 0.45 * noise(60, 11, 0.25) + 0.35 * noise(40, 12, 4), 0.15, 2.5), h, flat * rough
    if name == "tinsel":
        a = noise(90, 13)
        return np.clip(1 + 0.6 * a, 0.2, 2), 0.0015 * a, flat * rough
    if name == "linoleum":
        u = np.minimum(np.arange(N) % (N // 4), N // 4 - 1 - np.arange(N) % (N // 4)) / (N / 4)
        line = np.minimum(np.minimum.outer(u, u) * 60, 1)
        return (0.8 + 0.2 * line) * (1 + 0.05 * noise(24, 14)), 0.0006 * line, rough + 0.05 * noise(8, 15)
    if name in ("curtain", "cloth_plain"):
        # A plain weave, a thread a millimetre or so, some threads thicker than others.
        t = np.arange(N) * 2 * np.pi * 256 / N
        slub = 0.35 * noise(120, 22, 14) * np.sin(t)[:, None] + 0.35 * noise(120, 23, 1 / 14) * np.sin(t)[None, :]
        weave = np.sin(t)[:, None] * np.sin(t)[None, :]
        return 1 + 0.07 * weave + 0.05 * slub + 0.025 * noise(9, 24), 0.00012 * weave + 0.0001 * slub, flat * rough
    if name == "tile":
        u = np.minimum(np.arange(N) % (N // 4), N // 4 - 1 - np.arange(N) % (N // 4)) / (N / 4)
        d = np.minimum.outer(u, u) * 0.15  # metres from the joint
        face = np.clip((d - 0.002) / 0.003, 0, 1)
        each = np.random.default_rng(31).normal(0, 1, (4, 4)).repeat(N // 4, 0).repeat(N // 4, 1)
        return (0.72 + 0.28 * face) * (1 + 0.025 * each * face), 0.0011 * face**0.5 + 0.00005 * noise(9, 32), np.where(face > 0.5, rough + 0.02 * noise(5, 33), 0.85)
    if name == "wallpaper_small":
        y, x = np.mgrid[0:N, 0:N] / N
        stripe = 0.5 + 0.5 * np.tanh(9 * np.sin(x * 2 * np.pi * 6))
        motif = np.zeros((N, N))
        for k in range(12):  # a sprig of three leaves and a bud, every other stripe, shifted by half
            cx, cy = (k % 6 + 0.75) / 6, (k // 6 + (k % 2) * 0.5 + 0.25) / 2 % 1
            for a, far, long, wide in ((0.5, 0.03, 0.024, 0.008), (2.6, 0.03, 0.024, 0.008), (1.57, 0.036, 0.018, 0.012), (4.71, 0.026, 0.03, 0.002)):
                dx, dy = (x - cx - far * np.cos(a) + 0.5) % 1 - 0.5, (y - cy + far * np.sin(a) + 0.5) % 1 - 0.5
                along, over = dx * np.cos(a) - dy * np.sin(a), dx * np.sin(a) + dy * np.cos(a)
                motif = np.maximum(motif, np.clip(1.6 - 1.6 * ((along / long) ** 2 + (over / wide) ** 2), 0, 1))
        return 1 + 0.07 * stripe - 0.34 * motif + 0.015 * noise(60, 34), 0.00006 * noise(80, 35), flat * rough
    if name == "lace":
        y, x = np.mgrid[0:N, 0:N] / N
        u, v = x * 2 % 1 - 0.5, y * 2 % 1 - 0.5
        r, a = np.hypot(u, v), np.arctan2(v, u)
        thread = lambda d, w: np.clip(1.5 - np.abs(d) / w, 0, 1)
        on = np.maximum.reduce([thread(r - 0.05, 0.02), thread(r - 0.16, 0.014), thread(r - 0.29, 0.014), thread(r - 0.45 - 0.02 * np.cos(a * 16), 0.018)])
        on = np.maximum(on, np.where(r < 0.29, thread(np.sin(a * 6) * r / 6, 0.012), 0))
        on = np.maximum(on, np.where((r >= 0.29) & (r < 0.46), thread(np.sin(a * 12) * r / 12, 0.011), 0))
        corner = np.hypot(np.abs(u) - 0.5, np.abs(v) - 0.5)
        on = np.maximum.reduce([on, thread(corner - 0.1, 0.016), thread(corner - 0.02, 0.03), np.where(r > 0.45, thread(np.abs(np.abs(u) - np.abs(v)), 0.012), 0)])
        return 0.8 + 0.25 * on + 0.04 * noise(200, 36), 0.0005 * on + 0.0001 * noise(260, 37), np.where(on > 0.35, 1.0, 0.0)
    if name == "plush":
        # Short pile, brushed downward but lying as it was last touched: every hair a streak along a way that wanders, in tufts that part and show the shade between them.
        turn = 0.6 * noise(6, 41) + 0.3 * noise(17, 42)
        dy, dx = np.cos(turn), np.sin(turn)
        y, x = np.mgrid[0:N, 0:N].astype(float)

        def streaks(cells: float, seed: int, long: int) -> np.ndarray:
            grain, out = noise(cells, seed), np.zeros((N, N))
            for s in np.linspace(-1, 1, 15):
                out += (1 - 0.6 * abs(s)) * ndimage.map_coordinates(grain, [(y + s * long * dy) % N, (x + s * long * dx) % N], order=1, mode="wrap")
            return out / out.std()

        hair, tuft = streaks(340, 43, 13), streaks(120, 44, 20)
        part = np.clip(-tuft - 0.5, 0, 2)
        return np.clip(1 + 0.14 * hair + 0.085 * tuft - 0.085 * part + 0.05 * noise(12, 45), 0.25, 1.9), 0.00016 * hair + 0.00035 * tuft - 0.0002 * part, flat * rough
    if name in ("lit", "screen"):
        return flat, flat * 0, flat * rough
    # Paint, plastic, metal: nearly flat, with the orange peel and wear that keep a highlight from being a line drawn with a ruler.
    return 1 + 0.02 * noise(6, 16) + 0.012 * noise(50, 17), 0.00012 * noise(40, 18) + 0.00035 * noise(7, 19), rough + 0.06 * noise(5, 20) + 0.03 * noise(60, 21)


OUT.mkdir(parents=True, exist_ok=True)
for name, s in PALETTE.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    if name in SHEETS and not (IN / name).exists():
        print(f"{name}: not made yet, grey instead")
        s = s._replace(source=None, base=(128, 128, 128))
    if s.source:
        folder = IN / s.source
        colour = picture(folder, "_diff", "_col", "color")
        relief, r = picture(folder, "nor_gl", "normalgl"), picture(folder, "rough")
        if r is None and (arm := picture(folder, "_arm")) is not None:
            r = arm[..., 1:2]
        if colour is None:
            raise SystemExit(f"{name}: no colour picture in {folder}")
        if s.turned:  # a quarter to the left; what sloped across slopes along
            colour = np.rot90(colour)
            if relief is not None:
                relief = np.rot90(relief)
                relief = np.stack([1 - relief[..., 1], relief[..., 0], relief[..., 2]], -1)
            r = np.rot90(r) if r is not None else r
        c = lin(colour)
        xy = relief[..., :2] if relief is not None else np.full((N, N, 2), 0.5)
        r = r[..., 0] if r is not None else np.full((N, N), s.rough)
        r = np.clip(r - r.mean() + s.rough, 0.04, 1)
        if s.kind == "leaf":
            r = picture(folder, "opacity")[..., 0]
            solid = r[..., None] > 0.5
            # Between the needles the mean green, or their edges would be rimmed with the picture's ground.
            c = np.where(solid, c, c[solid[..., 0]].mean(0))
        # Slow light and dark across a photograph gives its tile away.
        g = c.mean(-1)
        if s.kind != "leaf" and name not in SHEETS:
            c = c * (g.mean() / np.maximum(ndimage.gaussian_filter(g, N / 7, mode="wrap"), 1e-3))[..., None]
        if s.calm:
            c = c.mean((0, 1)) ** s.calm * np.maximum(c, 1e-4) ** (1 - s.calm)
    else:
        g, h, r = made(name, s.metres, s.rough)
        c = np.repeat(np.broadcast_to(g, (N, N))[..., None], 3, -1).copy()
        xy = slope(np.broadcast_to(h, (N, N)), s.metres)
        r = np.clip(np.broadcast_to(r, (N, N)), 0.04, 1)
    if s.base:
        want = lin(np.array(s.base) / 255)
        if s.source:  # keep a quarter of the photograph's own play of colour
            grey = c.mean(-1, keepdims=True)
            c = grey * (0.75 + 0.25 * (c / c.mean((0, 1))) / np.maximum(grey / grey.mean(), 1e-3))
        c = c / c.mean((0, 1)) * want
    xy = 0.5 + (xy - 0.5) * s.bump
    Image.fromarray((srgb(c) * 255 + 0.5).astype(np.uint8)).save(OUT / f".{name}_c.png")
    Image.fromarray((np.clip(np.concatenate([xy, r[..., None]], -1), 0, 1) * 255 + 0.5).astype(np.uint8)).save(OUT / f".{name}_n.png")
    for k in "cn":  # whole or not at all: others are building meanwhile
        (OUT / f".{name}_{k}.png").replace(OUT / f"{name}_{k}.png")
print(f"{len(list(OUT.glob('[!.]*_c.png')))} textures in {OUT}")
