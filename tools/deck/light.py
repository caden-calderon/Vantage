"""What one side of the bridge throws on the deck's snow: src/scenes/bridge/deckmap.ts.

    uv run tools/deck/light.py [RAYS]

Rays leave the snow toward one side. They end in the glowing air, whose light is the page's own `airLight`, or on the railing
and its lions, whose light is already baked into their textures; so this is run again whenever the stone is, and needs no Blender.
The other side is the same thing mirrored, so the page reads the picture twice a point.

Light is kept as a vector: along the bridge it cancels out, so two numbers say how bright level snow is and how low the light comes in.
  red    from the glowing air, on level snow     sqrt(value / AIR_MAX)
  green  how level that light comes in           across / (across + down)
  blue   from the lamps by way of lit stone      sqrt(value / LAMP_MAX)
  alpha  how level that comes in
A second picture has the same for the lights of the other hills (tools/lights.py), whose six numbers stand on the stone's corners:
  red    from a low sky on this side, past the railing and back off its stone     sqrt(value / NEAR_SKY)
  green  how level that comes in
  blue   from the ice: off the stone it lights, and out of the air over it         sqrt(value / BELOW)
  alpha  from a low sky on the other side, back off this side's stone              sqrt(value / FAR_SKY)
Across the picture: distance from the railing's foot, finer close to it. Down it: along a bay from post to post.
All railings and lions are averaged: seen from the snow they hardly differ (the run says by how much), and one picture has no seams.
"""
# /// script
# dependencies = ["numpy", "embreex", "pillow", "scipy", "trimesh"]
# ///
from __future__ import annotations

import base64
import json
import math
import os
import struct
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from trimesh.ray.ray_pyembree import RayMeshIntersector

ROOT = Path(__file__).resolve().parents[2]
# As in src/scenes/bridge/layout.ts and light.ts.
BAY, RAIL_X, LAMP, EDGE = 150 / 63, 3.42, (3.78, 0.02), (3.55, 1.0)
FOOT, ACROSS = 3.26, 6.54
AIR = (0.024, 0.7, 0.14)
AIR_MAX, LAMP_MAX = 0.02, 0.04
NEAR_SKY, BELOW, FAR_SKY = 0.6, 0.12, 0.12
# As in tools/lights.py and light.ts. ICE_HAZE: how bright the air over the ice is against the ice, in the one mood that has it: `air` over `below`.
MOST, ICE_HAZE, ICE = (1.25, 1.25, 1.1, 1.5, 1.5, 0.4), 0.27, (5.4, 9.0, -2.1)
W, H = 64, 48
# Whatever stone there is, however many railings and lions.
RAILS = sorted(p.stem for p in (ROOT / "baked/stone").glob("rail_*.glb") if not p.stem.endswith("_mid"))
LIONS = sorted(p.stem for p in (ROOT / "baked/lions").glob("*.glb") if not p.stem.endswith("_mid"))
OUT = ROOT / "src/scenes/bridge/deckmap.ts"
# How the `carved` shader in solids.ts turns baked light into brightness, and how pale it takes stone and snow to be.
STRIP_SCALE, GLOW_SCALE = 4.0 * 3.2, 0.026 * 2.5
STONE, SNOW = 0.5, 0.88


def glb(path: Path) -> dict[str, np.ndarray]:
    """The finest mesh of a file from tools/."""
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + n])
    at = 20 + n + 8

    def get(i: int) -> np.ndarray:
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        kind = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        return np.frombuffer(b, kind, a["count"] * size, at + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, size)
    node = next(q for q in j["nodes"] if q["name"].endswith("_near"))
    p = j["meshes"][node["mesh"]]["primitives"][0]
    return {"pos": get(p["attributes"]["POSITION"]) + np.array(node.get("translation", (0, 0, 0))), "uv": get(p["attributes"]["TEXCOORD_0"]), "tri": get(p["indices"]).reshape(-1, 3).astype(np.int64)}


class Stone:
    """Several carvings in one place, and what each point of them gives back."""

    def __init__(self, parts: list[tuple[str, float]], more: bool = False) -> None:
        pos, uv, tri, page, self.pages, n = [], [], [], [], [], 0
        names = sorted({name for name, _ in parts})
        # The other lights lie on the corners of the copy of this mesh in the _mid file.
        meshes = {name: glb(ROOT / "baked" / f"{name}{'_mid' if more else ''}.glb") for name in names}
        self.more = np.concatenate([np.frombuffer((ROOT / "baked" / f"{name}_more.bin").read_bytes(), np.uint8).reshape(-1, 6)[:len(meshes[name]["pos"])] for name, _ in parts]) / 255 if more else None
        for name in names:
            self.pages.append(np.asarray(Image.open(ROOT / "baked" / f"{name}.png").convert("RGB"), np.float32) / 255)
        for name, z in parts:
            m = meshes[name]
            pos.append(m["pos"] + (RAIL_X, 0, z))
            uv.append(m["uv"])
            tri.append(m["tri"] + n)
            page.append(np.full(len(m["tri"]), names.index(name)))
            n += len(m["pos"])
        self.pos, self.uv, self.tri, self.page = (np.concatenate(a) for a in (pos, uv, tri, page))
        self.rays = RayMeshIntersector(trimesh.Trimesh(self.pos, self.tri, process=False))

    def glow(self, hit: np.ndarray, o: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Brightness toward the snow where rays strike: from the lamps, from the air; of the other lights, from the near sky, the ice, the far sky."""
        a, b, c = (self.pos[self.tri[hit, k]] for k in range(3))
        e1, e2 = b - a, c - a
        p = np.cross(v, e2)
        det = np.einsum("ij,ij->i", e1, p)
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        s = o - a
        u = np.einsum("ij,ij->i", s, p) / det
        w = np.einsum("ij,ij->i", v, np.cross(s, e1)) / det
        st = self.uv[self.tri[hit, 0]] * (1 - u - w)[:, None] + self.uv[self.tri[hit, 1]] * u[:, None] + self.uv[self.tri[hit, 2]] * w[:, None]
        out = np.empty((len(hit), 2 if self.more is None else 3), np.float32)
        if self.more is not None:
            at = self.tri[hit]
            soft = (self.more[at[:, 0]] * (1 - u - w)[:, None] + self.more[at[:, 1]] * u[:, None] + self.more[at[:, 2]] * w[:, None]) ** 2 * MOST
        for k, page in enumerate(self.pages):
            on = self.page[hit] == k
            ij = np.clip((st[on] * page.shape[0]).astype(int), 0, page.shape[0] - 1)
            got = page[ij[:, 1], ij[:, 0]]
            snow = np.clip((got[:, 2] - 0.25) / 0.45, 0, 1)
            air = got[:, 1] ** 2 * 1.6
            pale = STONE + (SNOW - STONE) * snow
            if self.more is not None:
                out[on] = pale[:, None] * soft[on][:, [0, 5, 1]]
                continue
            out[on, 0] = pale * got[:, 0] ** 2 * STRIP_SCALE
            out[on, 1] = pale * air * GLOW_SCALE * (air / 0.3 + 0.02) ** 0.9 * (1 + 1.4 * snow)
        return out


def air_light(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """`airLight` in light.ts on level ground."""
    el = math.hypot(EDGE[0] - LAMP[0], EDGE[1] - LAMP[1])
    k, direct, many = AIR[1], 0.0, 0.0
    e2 = (k * v[..., 2:3] * np.array([0.383, 0.924])) ** 2
    for s in (-1, 1):
        dx, dy = p[..., 0] * s - LAMP[0], p[..., 1] - LAMP[1]
        r = np.maximum(np.hypot(dx, dy), 0.18)
        nx, ny = dx / r, dy / r
        a2 = (1 + k * (nx * s * v[..., 0] + ny * v[..., 1])[..., None] * np.array([0.924, 0.383])) ** 2
        phase = ((a2 + e2) / (a2 - e2) ** 2).sum(-1) * 0.5 * (1 - k * k)
        c = (EDGE[0] - LAMP[0]) / el * ny - (EDGE[1] - LAMP[1]) / el * nx
        t = np.clip((-c + 0.035) / 0.07, 0, 1)
        aim = np.maximum(0, nx * 0.21 + ny * 0.978)
        direct = direct + t * t * (3 - 2 * t) * (aim * aim * 0.95 + 0.05) * phase / (r * (1 + AIR[0] * 0.65 * r))
        many = many + 1 / ((r + 5) * (1 + 0.028 * r))
    return direct + AIR[2] * many


def low_sky(v: np.ndarray) -> np.ndarray:
    """`low_sky` in tools/lights.py: gives 1 to a wall facing +x."""
    def raw(v: np.ndarray) -> np.ndarray:
        flat = np.maximum(np.hypot(v[..., 0], v[..., 2]), 1e-6)
        up = np.degrees(np.arcsin(np.clip(v[..., 1], -1, 1)))
        return np.where(up > 0, np.exp(-up / 13), 0.12) * np.maximum(v[..., 0] / flat, 0) ** 1.5
    a, h = np.meshgrid((np.arange(720) + 0.5) / 720 * 2 * math.pi, (np.arange(360) + 0.5) / 360 * math.pi - math.pi / 2)
    w = np.stack([np.cos(a) * np.cos(h), np.sin(h), np.sin(a) * np.cos(h)], -1)
    return raw(v) * math.pi / (raw(w) * np.maximum(w[..., 0], 0) * np.cos(h)).sum() / (2 * math.pi / 720 * math.pi / 360)


def ice_air(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """`iceAir` in light.ts on level ground two metres and a half up a swell."""
    k, y, h, total = AIR[1], p[..., 1], np.maximum(p[..., 1] + 2.5 - ICE[2], 0.05), 0.0
    to = ICE[0] + 1.1 * ICE[1]
    for s in (-1, 1):
        x = p[..., 0] * s
        near = np.full_like(x, ICE[0])
        near = np.where((x < 4.1) & (y > -0.3), np.maximum(near, x + (4.1 - x) * h / np.maximum(y, 0.02)), near)
        near = np.where(x < EDGE[0], np.maximum(near, x + (EDGE[0] - x) * h / np.maximum(y - EDGE[1], 0.02)), near)
        a, b = np.arctan2(near - x, h), np.arctan2(to - x, h)
        mid = a + 0.35 * (b - a)
        toward = 1 - k * (np.sin(mid) * s * v[..., 0] - np.cos(mid) * v[..., 1])
        t = np.clip((near - to) / (ICE[0] + 0.35 * (to - ICE[0]) - to), 0, 1)
        total = total + np.where(near < to, (b - a) * (1 - k * k) / toward ** 2 * t * t * (3 - 2 * t), 0)
    return total * np.exp(-0.07 * h)


SKY = (40, 96, 128)         # places across the deck, heights, headings


def sky(xs: np.ndarray, light: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Brightness of the air from each place across the deck, toward the +x half of the sky: heights evenly in sine, headings from -z to +z."""
    up = (np.arange(SKY[1]) + 0.5) / SKY[1]
    round_ = (np.arange(SKY[2]) + 0.5) / SKY[2] * math.pi - math.pi / 2
    up, round_ = np.meshgrid(up, round_, indexing="ij")
    flat = np.sqrt(1 - up * up)
    v = np.stack([flat * np.cos(round_), up, flat * np.sin(round_)], -1)
    out = np.zeros((len(xs), *up.shape), np.float32)
    for i, x in enumerate(xs):
        d0 = 0.0
        for d1 in np.geomspace(0.04, 170, 110):
            d = 0.5 * (d0 + d1)
            q = np.array([x, 0.02, 0]) + v * d
            out[i] += light(q, v) * math.exp(-AIR[0] * d) * AIR[0] * (d1 - d0)
            d0 = d1
    return out


def bake(stone: Stone, rays: int, air: np.ndarray, xs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(H, W, lamp or air, across or down): light from one side, over pi, as a vector."""
    n = int(math.sqrt(rays))
    kinds = 2 if stone.more is None else 3
    out = np.zeros((H, W, kinds, 2))
    a, b = np.meshgrid(np.arange(n), np.arange(n))
    a, b = a.ravel(), b.ravel()
    u = (np.arange(W) + 0.5) / W
    px = FOOT - ACROSS * u * u
    for row in range(H):
        z = (row + 0.5) / H * BAY
        # Stand on the drift where there is one.
        down = np.stack([px, np.full(W, 0.5), np.full(W, z)], 1)
        hit = stone.rays.intersects_location(down, np.tile([0.0, -1, 0], (W, 1)), multiple_hits=False)
        y = np.zeros(W)
        y[hit[1]] = np.maximum(hit[0][:, 1], 0)
        # Rays leave thickest upward, as light counts on level snow.
        s, t = (a[None] + rng.random((W, n * n))) / n, (b[None] + rng.random((W, n * n))) / n
        r, head = np.sqrt(s), t * math.pi - math.pi / 2
        v = np.stack([r * np.cos(head), np.sqrt(np.maximum(1 - s, 1e-6)), r * np.sin(head)], -1)
        o = np.stack(np.broadcast_arrays(px[:, None], (y + 0.004)[:, None], z), -1) + np.zeros_like(v)
        v, o = v.reshape(-1, 3), o.reshape(-1, 3)
        first = stone.rays.intersects_first(o, v)
        on = first >= 0
        light = np.zeros((len(v), kinds), np.float32)
        light[on] = stone.glow(first[on], o[on], v[on])
        w = v[~on]
        place = np.interp(o[~on, 0], xs, np.arange(len(xs)))
        light[~on, 1] = map_coordinates(air, [place, w[:, 1] * SKY[1] - 0.5, (np.arctan2(w[:, 2], w[:, 0]) / math.pi + 0.5) * SKY[2] - 0.5], order=1, mode="nearest")
        if stone.more is not None:
            light[~on, 1] *= ICE_HAZE
            light[~on, 0] = low_sky(w)
        # Half the hemisphere: the mean of these is twice this side's share.
        lean = np.minimum(v[:, 0] / v[:, 1], 30)
        light = light.reshape(W, -1, kinds)
        out[row, :, :, 1] = light.mean(1) / 2
        out[row, :, :, 0] = (light * lean.reshape(W, -1, 1)).mean(1) / 2
    return out


def one(v: int, rays: int, air: np.ndarray, xs: np.ndarray, more: bool = False) -> np.ndarray:
    rails, lions = ([n for n in names if not more or (ROOT / "baked" / kind / f"{n}_more.bin").exists()] for kind, names in (("stone", RAILS), ("lions", LIONS)))
    parts = [(f"stone/{rails[v % len(rails)]}", i * BAY) for i in range(-4, 5)] + [(f"lions/{lions[(i * 3 + v) % len(lions)]}", i * BAY) for i in range(-4, 6)]
    got = bake(Stone(parts, more), rays, air, xs, np.random.default_rng(v))
    # A stray ray slips past a seam now and then; light on snow is smooth along the bridge, and less so across it.
    return gaussian_filter(median_filter(got, (5, 1, 1, 1), mode="wrap"), (1.2, 0.5, 0, 0), mode=("wrap", "nearest", "nearest", "nearest"))


def main() -> None:
    rays = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    xs = np.linspace(FOOT - ACROSS, FOOT, SKY[0])
    air = sky(xs, air_light)
    n = len(RAILS)
    assert n and LIONS, "no baked stone"
    with ProcessPoolExecutor(min(n, 6)) as pool:
        all_ = np.stack(list(pool.map(one, range(n), [rays] * n, [air] * n, [xs] * n)))
        # The low sky and the other side's differ less from bay to bay than the lamps': two rows will do.
        ice = sky(xs, ice_air)
        o = np.stack(list(pool.map(one, range(2), [rays] * 2, [ice] * 2, [xs] * 2, [True] * 2))).mean(0)
    print(f"{n} railings, {len(LIONS)} lions")
    e = all_.mean(0)
    near = slice(int(W * 0.2), int(W * 0.5))
    for k, name in ((1, "air"), (0, "lamps")):
        g = all_[:, :, near, k, 1]
        print(f"{name}: railings differ by {g.std(0).mean() / g.mean():.1%}, along a bay {e[:, near, k, 1].std(0).mean() / g.mean():.1%}, most {e[..., k, 1].max():.4f}")
    level = lambda k: e[..., k, 0] / np.maximum(e[..., k, :].sum(-1), 1e-9)
    px = np.stack([np.sqrt(e[..., 1, 1] / AIR_MAX), level(1), np.sqrt(e[..., 0, 1] / LAMP_MAX), level(0)], -1)
    print("channels at most", px.reshape(-1, 4).max(0))
    assert px.max() <= 1, "raise AIR_MAX or LAMP_MAX"
    up = o[..., 1]
    more = np.stack([np.sqrt(up[..., 0] / NEAR_SKY), o[..., 0, 0] / np.maximum(o[..., 0, :].sum(-1), 1e-9), np.sqrt(up[..., 1] / BELOW), np.sqrt(up[..., 2] / FAR_SKY)], -1)
    print("of the other lights at most", more.reshape(-1, 4).max(0))
    assert more.max() <= 1, "raise NEAR_SKY, BELOW or FAR_SKY"
    second = base64.b64encode((more * 255 + 0.5).astype(np.uint8).tobytes()).decode()
    data = base64.b64encode((px * 255 + 0.5).astype(np.uint8).tobytes()).decode()
    OUT.write_text(f"""// Written by tools/deck/light.py: run that again after baking stone. It says what the channels are.
export const DECK_MAP = {{
  w: {W}, h: {H}, foot: {FOOT}, across: {ACROSS}, air: {AIR_MAX}, lamp: {LAMP_MAX}, out: {NEAR_SKY}, below: {BELOW}, back: {FAR_SKY},
  data: '{data}',
  more: '{second}',
}};
""")


if __name__ == "__main__":
    main()
