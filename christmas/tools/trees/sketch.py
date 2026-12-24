"""A quick picture without the graphics card: triangles drawn by numpy, lit about as the page lights trees (openness from tint alpha, wrapped light, bulbs without shadows, haze).
For the shape and the level changes; `look.py` has real light.

usage: tools/blender.sh -b --factory-startup -P tools/trees/sketch.py -- NAME VIEW ... [--level near|far|speck] [--day] [--size 960x600]      (views as in look.py)
       ... sketch.py -- row NAME ... [--level LEVEL]      ... sketch.py -- woods [--seed 3]      Several are separated by +.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit
from kit import KIT, PALETTE, ROOT, fresh, load, strength

if "--trial" in sys.argv:
    sys.argv.remove("--trial")
    kit.KIT = KIT = KIT / "trial"
OUT = ROOT / "out/preview/trees"
SKY = np.array([0.13, 0.24, 0.62]) * 0.028
linear = lambda c: np.where(np.asarray(c) <= 0.04045, np.asarray(c) / 12.92, ((np.asarray(c) + 0.055) / 1.055) ** 2.4)
_kept: dict[str, dict] = {}


def read(name: str) -> dict:
    """Corners of every level: place, normal, colour (linear), openness, whether it is snow, and light from the asset's own bulbs."""
    if name in _kept:
        return _kept[name]
    out = {}
    info = json.loads((KIT / f"{name}.json").read_text())
    live = [b for b in info["bulbs"] if not b["dead"]]
    at = np.array([b["at"] for b in live] or np.zeros((0, 3)))
    much = np.array([np.array(strength(b["kind"], b["color"])) * (1 - 0.7 * b["buried"]) for b in live] or np.zeros((0, 3)))
    for ob in load(name).objects:
        me = ob.data
        n = len(me.polygons) * 3
        v, vi = np.empty(len(me.vertices) * 3), np.empty(n, int)
        me.vertices.foreach_get("co", v)
        me.loops.foreach_get("vertex_index", vi)
        nor, tint, mi = np.empty(n * 3), np.empty(n * 4), np.empty(n // 3, int)
        me.corner_normals.foreach_get("vector", nor)
        me.color_attributes["tint"].data.foreach_get("color", tint)
        me.polygons.foreach_get("material_index", mi)
        p, nor, tint = v.reshape(-1, 3)[vi], nor.reshape(-1, 3), tint.reshape(-1, 4)
        white = np.array([m.name.startswith("snow") for m in me.materials])[mi].repeat(3)
        # Blue is not a colour there, but how far in from the rim.
        tint[white, 2] = tint[white, 0]
        uv = np.empty(n * 2)
        me.uv_layers["tile"].data.foreach_get("uv", uv)
        names = [m.name.split(".")[0] for m in me.materials]
        base = np.array([linear(np.array(PALETTE[k].base or (96, 84, 72)) / 255) for k in names])[mi].repeat(3, 0)
        kind = np.array([1 if k == "snow" else 2 if k == "lit" else 3 if k == "sprig" else 0 for k in names])[mi].repeat(3)
        lit = np.zeros((n, 3))
        for a in range(0, n, 4000):
            if not len(at):
                break
            d = at[None] - p[a : a + 4000, None]
            r2 = (d**2).sum(2) + 0.0025
            wrap = 0.35 if len(at) else 0
            c = np.clip(((d * nor[a : a + 4000, None]).sum(2) / np.sqrt(r2) + wrap) / (1 + wrap), 0, 1)
            lit[a : a + 4000] = (c / r2) @ much
        out[ob.name.split(".")[1]] = {"p": p, "n": nor, "c": base * tint[:, :3] * 2, "o": tint[:, 3], "k": kind, "uv": uv.reshape(-1, 2), "lit": lit * 26 / (4 * np.pi**2)}
    _kept[name] = {**out, "info": info, "live": live}
    return _kept[name]


def spray() -> tuple[np.ndarray, np.ndarray]:
    """The picture of needles at a quarter of its size, against its mean, and where it is not cut away. Lowest row first."""
    if "spray" not in _kept:
        got = []
        for k in "cn":
            im = bpy.data.images.load(str(kit.TEX / f"sprig_{k}.png"))
            im.colorspace_settings.name = "Non-Color"
            a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
            im.pixels.foreach_get(a)
            a = a.reshape(im.size[1] // 2, 2, im.size[0] // 2, 2, 4).mean((1, 3))
            got.append(a)
        _kept["spray"] = {"c": linear(got[0][..., :3]) / linear(np.array(PALETTE["sprig"].base) / 255), "a": got[1][..., 2] > 0.42}
    return _kept["spray"]["c"], _kept["spray"]["a"]


class Picture:
    def __init__(self, size: str, day: bool, eye: np.ndarray, to: np.ndarray, fov: float) -> None:
        self.w, self.h = (int(k) * 2 for k in size.split("x"))
        self.day, self.eye = day, np.asarray(eye, float)
        z = np.asarray(to, float) - self.eye
        z /= np.linalg.norm(z)
        x = np.cross(z, (0, 0, 1))
        x /= np.linalg.norm(x)
        self.axes = np.stack([x, np.cross(x, z), z])
        self.f = self.w / 2 / np.tan(np.radians(fov) / 2)
        self.sky = np.array([0.62, 0.68, 0.72]) if day else SKY * 0.55
        # Flat snow to the horizon.
        j, i = np.mgrid[0 : self.h, 0 : self.w]
        ray = np.stack([(i - self.w / 2) / self.f, -(j - self.h / 2) / self.f, np.ones_like(i, float)], -1) @ self.axes
        down = ray[..., 2] < -1e-4
        far = np.where(down, -self.eye[2] / np.where(down, ray[..., 2], -1), 1e9)
        self.depth = np.where(down, far, np.inf)
        haze = np.exp(-0.02 * np.minimum(far * np.linalg.norm(ray, axis=-1), 1e4))[..., None]
        self.rgb = np.where(down[..., None], (np.array([0.8, 0.83, 0.86]) if day else SKY * 0.8) * haze + self.sky * (1 - haze), self.sky)

    def draw(self, m: dict, at: tuple[float, float] = (0, 0), yaw: float = 0, scale: float = 1) -> None:
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        p, n = m["p"] * scale @ turn.T + [*at, 0], m["n"] @ turn.T
        # Snow seen from its inner side is shaded as the dark underside it is.
        t = p.reshape(-1, 3, 3)
        away = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * (t[:, 0] - self.eye)).sum(1).repeat(3) > 0
        n = np.where((away & (m["k"] == 1))[:, None], -n, n)
        up = 0.5 + 0.5 * n[:, 2:3]
        if self.day:
            sun = np.clip((n @ np.array([0.5, -0.45, 0.74]) + 0.2) / 1.2, 0, 1)[:, None]
            light = (0.25 + 0.4 * up) * m["o"][:, None] + 0.45 * sun * (0.4 + 0.6 * m["o"][:, None])
        else:
            light = SKY * (0.25 + 0.75 * up) * m["o"][:, None] ** 1.3 + m["lit"] * (0.35 + 0.65 * m["o"][:, None])
        rgb = np.where(m["k"][:, None] == 2, m["c"] * 0.9, m["c"] * light)
        q = (p - self.eye) @ self.axes.T
        haze = np.exp(-0.02 * np.linalg.norm(q, axis=1))[:, None]
        rgb = rgb * haze + self.sky * (1 - haze)
        z = q[:, 2].reshape(-1, 3)
        good = np.flatnonzero(z.min(1) > 0.05)
        x, y = (self.w / 2 + self.f * q[:, 0] / np.maximum(q[:, 2], 0.05)).reshape(-1, 3), (self.h / 2 - self.f * q[:, 1] / np.maximum(q[:, 2], 0.05)).reshape(-1, 3)
        x0, x1 = np.maximum(0, np.ceil(x.min(1) - 0.5)).astype(int), np.minimum(self.w - 1, np.floor(x.max(1) - 0.5)).astype(int)
        y0, y1 = np.maximum(0, np.ceil(y.min(1) - 0.5)).astype(int), np.minimum(self.h - 1, np.floor(y.max(1) - 0.5)).astype(int)
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        rgb = rgb.reshape(-1, 3, 3)
        kind, uv = m["k"][::3], m["uv"].reshape(-1, 3, 2)
        if (kind == 3).any():
            colour, cut = spray()
        for i in good[(x1[good] >= x0[good]) & (y1[good] >= y0[good]) & (np.abs(area[good]) > 1e-6)]:
            gx, gy = np.arange(x0[i], x1[i] + 1) + 0.5, (np.arange(y0[i], y1[i] + 1) + 0.5)[:, None]
            (a, b, c_), (d, e, f) = x[i], y[i]
            v = ((gx - a) * (f - d) - (c_ - a) * (gy - d)) / area[i]
            w = ((b - a) * (gy - d) - (gx - a) * (e - d)) / area[i]
            u = 1 - v - w
            deep = 1 / (u / z[i, 0] + v / z[i, 1] + w / z[i, 2] + 1e-12)
            part = self.depth[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1]
            hit = (u >= 0) & (v >= 0) & (w >= 0) & (deep < part)
            if kind[i] == 3 and hit.any():
                at = np.clip(((u[..., None] / z[i, 0] * uv[i, 0] + v[..., None] / z[i, 1] * uv[i, 1] + w[..., None] / z[i, 2] * uv[i, 2]) * deep[..., None] * len(cut)).astype(int), 0, len(cut) - 1)
                hit &= cut[at[..., 1], at[..., 0]]
                if hit.any():
                    part[hit] = deep[hit]
                    self.rgb[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1][hit] = np.stack([u[hit], v[hit], w[hit]], -1) @ rgb[i] * colour[at[..., 1], at[..., 0]][hit]
                continue
            if hit.any():
                part[hit] = deep[hit]
                self.rgb[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1][hit] = np.stack([u[hit], v[hit], w[hit]], -1) @ rgb[i]

    def bulbs(self, live: list[dict]) -> None:
        for b in live:
            q = self.axes @ (np.array(b["at"]) + np.array(b["dir"]) * 0.026 - self.eye)
            if q[2] < 0.1 or b["buried"] > 0.3:
                continue
            big = 0.0145 if b["kind"] == "c9" else 0.004
            r = max(1.6, self.f * big / q[2])
            i, j = self.w / 2 + self.f * q[0] / q[2], self.h / 2 - self.f * q[1] / q[2]
            c = np.array(strength(b["kind"], b["color"]))
            c = c / c.max() * 0.55
            a0, a1, b0, b1 = int(max(0, i - 4 * r)), int(min(self.w, i + 4 * r + 1)), int(max(0, j - 4 * r)), int(min(self.h, j + 4 * r + 1))
            if a0 >= a1 or b0 >= b1:
                continue
            gx, gy = np.arange(a0, a1) + 0.5 - i, (np.arange(b0, b1) + 0.5 - j)[:, None]
            d = np.sqrt(gx**2 + gy**2) / r
            seen = self.depth[b0:b1, a0:a1] > q[2] - 0.03
            self.rgb[b0:b1, a0:a1] += (np.where(d < 1, 1.0, 0.10 * np.exp(-(d - 1) * 1.3)) * seen)[..., None] * c

    def save(self, path: Path) -> None:
        c = self.rgb.reshape(self.h // 2, 2, self.w // 2, 2, 3).mean((1, 3)) * (1.0 if self.day else 9.0)
        c = c if self.day else 1 - np.exp(-c)
        c = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 1e-9, None) ** (1 / 2.4) - 0.055)
        im = bpy.data.images.new("sketch", self.w // 2, self.h // 2)
        im.pixels.foreach_set(np.dstack([np.clip(c, 0, 1)[::-1], np.ones(c.shape[:2])]).astype(np.float32).ravel())
        path.parent.mkdir(parents=True, exist_ok=True)
        im.filepath_raw, im.file_format = str(path), "PNG"
        im.save()
        print("wrote", path, flush=True)


def one(args: list[str]) -> None:
    opt, flags, words = {"--size": "960x600", "--level": "near", "--seed": "3"}, set(), []
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a.startswith("--"):
            flags.add(a)
        else:
            words.append(a)
    name, views, day, level = words[0], words[1:] or ["10"], "--day" in flags, opt["--level"]
    tail = "_day" if day else ""
    if name == "woods":
        pic = Picture(opt["--size"], day, np.array([0, -1, 1.65]), np.array([0.4, 14, 2.3]), 72)
        for kind, x, y, yaw, scale, far in stands(int(opt["--seed"])):
            pic.draw(read(kind)["near" if far < 14 else "far" if far < 40 else "speck"], (x, y), yaw, scale)
        pic.save(OUT / f"sketch_woods{tail}.png")
        return
    if name == "row":
        boxes = [read(n)["info"]["box"] for n in views]
        long = sum(b[1][0] - b[0][0] + 0.3 for b in boxes)
        pic, at = Picture(opt["--size"], day, np.array([long / 2, -long * 0.62, 1.65]), np.array([long / 2, 0, long * 0.17]), 80), 0.0
        for n, b in zip(views, boxes):
            pic.draw(read(n)[level], (at - b[0][0], 0))
            at += b[1][0] - b[0][0] + 0.3
        pic.save(OUT / f"sketch_row_{level}{tail}.png")
        return
    a = read(name)
    top, wide = a["info"]["box"][1][2], max(a["info"]["box"][1][0] - a["info"]["box"][0][0], 3) * 1.08
    for i, v in enumerate(views):
        if v == "levels":
            order = [k for k in ("near", "far", "speck") if k in a]
            pic = Picture(opt["--size"], day, np.array([0, -wide * len(order) * 0.75, 1.65]), np.array([0, 0, top * 0.5]), 70)
            for k, part in enumerate(order):
                pic.draw(a[part], ((k - (len(order) - 1) / 2) * wide, 0))
            pic.save(OUT / f"sketch_{name}_levels{tail}.png")
            continue
        if ">" in v:
            v, _, f = v.partition("@")
            e, t = (np.array(list(map(float, p.split(",")))) for p in v.split(">"))
            fov, word = float(f or 60), f"view{i}"
        elif v == "up":
            e, t, fov, word = np.array([0.9, -1.6, 1.65]), np.array([0, 0.4, top * 0.6]), 80, "up"
        else:
            d = float(v)
            e, t = np.array([d * 0.3, -d * 0.954, 1.65]), np.array([0, 0, 1.9 if d < 6 else min(top * 0.42, d * 0.5)])
            fov, word = 72 if d < 20 else 40, v
        pic = Picture(opt["--size"], day, e, t, fov)
        pic.draw(a[level])
        if not day:
            pic.bulbs(a["live"])
        pic.save(OUT / f"sketch_{name}_{word}{'' if level == 'near' else '_' + level}{tail}.png")


def stands(seed: int) -> list[tuple[str, float, float, float, float, float]]:
    """Forty trees as the plan would stand them, with a way through: (name, x, y, yaw, scale, metres from the eye)."""
    rng = np.random.default_rng(seed)
    have = {p.stem for p in KIT.glob("*.json")}
    sorts = [("maple", 5, 0.3), ("spruce", 5, 0.5), ("birch", 3, 0.08), ("snag", 3, 0.12)]
    out: list[tuple[str, float, float, float, float, float]] = []
    put: list[tuple[float, float, float]] = []
    for _ in range(4000):
        if len(out) == 40:
            break
        x, y, r = rng.uniform(-14, 14), rng.uniform(1.5, 40), rng.uniform(1.5, 2.6)
        if abs(x - 0.06 * y) < 1.4 or abs(x) > 3 + y * 0.6 or any(np.hypot(x - a, y - b) < r + c for a, b, c in put):
            continue
        sort, n, _ = sorts[rng.choice(4, p=[q[2] for q in sorts])]
        name = f"{sort}_{rng.integers(1, n)}"
        if name in have:
            put.append((x, y, r))
            out.append((name, x, y, float(rng.uniform(0, 6.28)), float(rng.uniform(0.7, 1.35)), float(np.hypot(x, y + 1))))
    return out


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    fresh()
    while args:
        k = args.index("+") if "+" in args else len(args)
        one(args[:k])
        args = args[k + 1 :]


if __name__ == "__main__":
    main()
