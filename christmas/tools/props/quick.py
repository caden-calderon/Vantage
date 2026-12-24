"""A drawing of props in a few seconds, without the graphics card and its queue: a z-buffer in numpy, plain daylight, a made-up sky in whatever shines. For shapes, colours and paint lines;
look.py is for light.

usage: tools/blender.sh -b --factory-startup -P tools/props/quick.py -- NAME[:VIEW,VIEW] ... [--far] [--night] [--air] [--size 480x400] [--across 4] [--out quick]
Views as in look.py. --night: only what glows, over a dim blue sky. --air: no ground, for what flies.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "kit")]
from kit import PALETTE, ROOT, fresh, load

SIDES = {"front": (0, -1, 0.15), "left": (-0.8, -0.75, 0.25), "right": (0.8, -0.75, 0.25), "back": (0.4, 1, 0.3), "side": (1, 0, 0.12), "three": (-0.62, -0.78, 0.22), "high": (-0.5, -0.7, 0.8), "rear": (0.62, 0.78, 0.22)}


def linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gather(name: str, part: str) -> tuple[np.ndarray, ...]:
    col = load(name)
    me = next(o for o in col.objects if o.name.endswith(part)).data
    me.calc_loop_triangles()
    v, n = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops) * 3, np.float32)
    t, l, m = (np.empty(len(me.loop_triangles) * k, np.int32) for k in (3, 3, 1))
    tint = np.empty(len(me.loops) * 4, np.float32)
    me.vertices.foreach_get("co", v)
    me.corner_normals.foreach_get("vector", n)
    me.loop_triangles.foreach_get("vertices", t)
    me.loop_triangles.foreach_get("loops", l)
    me.loop_triangles.foreach_get("material_index", m)
    me.color_attributes["tint"].data.foreach_get("color", tint)
    l, tint = l.reshape(-1, 3), tint.reshape(-1, 4)
    # Blue of snow is not colour: how far in from its rim.
    white = np.isin(m, [i for i, x in enumerate(me.materials) if x.name.startswith("snow")])
    tint[l[white], 2] = tint[l[white], 0]
    return v.reshape(-1, 3)[t.reshape(-1, 3)], n.reshape(-1, 3)[l], tint[l], m, [x.name.split(".")[0] for x in me.materials]


def draw(p: np.ndarray, n: np.ndarray, tint: np.ndarray, mat: np.ndarray, names: list[str], eye: np.ndarray, at: np.ndarray, fov: float, w: int, h: int, night: bool, air: bool = False) -> np.ndarray:
    f = (at - eye) / np.linalg.norm(at - eye)
    r = np.cross(f, (0, 0, 1))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    # The ground too.
    g = 9.0
    k = np.array([(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)]) + (at[0], at[1], 0)
    parts = 24
    s = np.linspace(0, 1, parts + 1)
    ground = [[k[0] + (k[1] - k[0]) * a + (k[3] - k[0]) * b for a, b in q] for i in range(parts) for j in range(parts) for q in (((s[i], s[j]), (s[i + 1], s[j]), (s[i + 1], s[j + 1])), ((s[i], s[j]), (s[i + 1], s[j + 1]), (s[i], s[j + 1])))]
    p = np.concatenate([p, ground])
    n = np.concatenate([n, np.tile((0.0, 0, 1), (len(ground), 3, 1))])
    tint = np.concatenate([tint, np.tile((0.5, 0.5, 0.5, 0), (len(ground), 3, 1))])
    names = [*names, "snow"]
    mat = np.r_[mat, np.full(len(ground), len(names) - 1)]
    if air:
        p, n, tint, mat = (x[: -len(ground)] for x in (p, n, tint, mat))
    q = p - eye
    c = np.stack([q @ r, q @ u, q @ f], -1)
    ok = (c[..., 2] > 0.05).all(1)
    p, n, tint, mat, c = p[ok], n[ok], tint[ok], mat[ok], c[ok]
    zoom = w / 2 / math.tan(math.radians(fov) / 2)
    x, y, iz = w / 2 + zoom * c[..., 0] / c[..., 2], h / 2 + zoom * c[..., 1] / c[..., 2], 1 / c[..., 2]
    deep, who, bary = np.zeros((h, w)), np.full((h, w), -1), np.zeros((h, w, 3))
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    # Faces turned away are left out, as the page leaves them out.
    for i in np.flatnonzero(area > 1e-6):
        x0, x1 = max(0, int(x[i].min())), min(w - 1, int(x[i].max()) + 1)
        y0, y1 = max(0, int(y[i].min())), min(h - 1, int(y[i].max()) + 1)
        if x0 > x1 or y0 > y1:
            continue
        gx, gy = np.arange(x0, x1 + 1)[None] + 0.5, np.arange(y0, y1 + 1)[:, None] + 0.5
        a = ((x[i, 1] - gx) * (y[i, 2] - gy) - (x[i, 2] - gx) * (y[i, 1] - gy)) / area[i]
        b = ((x[i, 2] - gx) * (y[i, 0] - gy) - (x[i, 0] - gx) * (y[i, 2] - gy)) / area[i]
        e = 1 - a - b
        z = a * iz[i, 0] + b * iz[i, 1] + e * iz[i, 2]
        box = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        win = (a >= 0) & (b >= 0) & (e >= 0) & (z > deep[box])
        deep[box][win] = z[win]
        who[box][win] = i
        bary[box][win] = np.stack([a * iz[i, 0], b * iz[i, 1], e * iz[i, 2]], -1)[win] / z[win][:, None]
    sky = (0.05, 0.09, 0.22) if night else (0.42, 0.48, 0.56)
    out = np.tile(np.array(sky), (h, w, 1))
    hit = who >= 0
    i, b = who[hit], bary[hit]
    nn, tt, pp = (np.einsum("ij,ijk->ik", b, a[i]) for a in (n, tint, p))
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
    way = pp - eye
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    base = np.array([linear(np.array(PALETTE[x].base or (120, 105, 90)) / 255) for x in names])[mat[i]]
    colour = np.minimum(base * tt[:, :3] * 2, 1)
    sun = np.array((-0.45, -0.6, 0.65)) / np.linalg.norm((-0.45, -0.6, 0.65))
    light = 0.33 + 0.27 * nn[:, 2:3] + 0.75 * np.clip(nn @ sun, 0, 1)[:, None]
    shine = np.array([{"car": 0.5, "chrome": 1.0, "glass_dark": 0.7, "plastic": 0.25, "ice": 0.5}.get(x, 0.0) for x in names])[mat[i]][:, None]
    m = way - 2 * np.sum(way * nn, 1, keepdims=True) * nn
    env = np.where(m[:, 2:3] > 0, 0.55 + 0.4 * np.clip(m[:, 2:3], 0, 1), 0.25) + 1.5 * np.clip(m @ sun, 0, 1)[:, None] ** 60
    edge = 0.05 + 0.95 * (1 - np.clip(-np.sum(way * nn, 1, keepdims=True), 0, 1)) ** 5
    mirror = np.where(shine == 1.0, 0.75, edge * shine)
    c_ = colour * light * (1 - mirror) + env * mirror
    if night:
        c_ = c_ * np.array(sky) * 1.4
    lit = np.array([x == "lit" for x in names])[mat[i]]
    glow = tt[:, :3] * tt[:, 3:4] * 8 * (6 if night else 1.3)
    c_[lit] = (1 - np.exp(-glow[lit] * 0.55)) if night else np.clip(glow[lit], 0, 1)
    out[hit] = c_
    return np.clip(np.where(out <= 0.0031308, out * 12.92, 1.055 * np.maximum(out, 1e-9) ** (1 / 2.4) - 0.055), 0, 1)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "480x400", "--across": "4", "--out": "quick"}
    flags, words, shots = set(), [], []
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a.startswith("--"):
            flags.add(a)
        else:
            words.append(a)
    w, h = map(int, opt["--size"].split("x"))
    for word in words:
        name, _, views = word.partition(":")
        fresh()
        got = gather(name, ".far" if "--far" in flags else ".near")
        pts = got[0].reshape(-1, 3)
        pts = pts[pts[:, 2] > min(0.1, pts[:, 2].max() * 0.3)]
        lo, hi = pts.min(0), pts.max(0)
        lo[2] = min(lo[2], 0)
        mid, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        for v in (views or "three").split(","):
            fov, b = 40.0, mid
            if ">" in v:
                v, _, f = v.replace("/", ",").partition("@")
                fov = float(f or 40)
                e, b = (np.array(tuple(map(float, q.split(",")))) for q in v.split(">"))
            elif v == "close":
                b = np.array((mid[0], mid[1], lo[2] + (hi[2] - lo[2]) * 0.74))
                d = np.array((-0.4, -0.95, 0.12))
                e = b + d / np.linalg.norm(d) * size * 0.75
            else:
                d = np.array(SIDES[v], float)
                e = b + d / np.linalg.norm(d) * size * 1.45
                e[2] = max(e[2], 0.35)
            big = draw(*got, e, b, fov, w * 2, h * 2, "--night" in flags, "--air" in flags)
            shots.append(big.reshape(h, 2, w, 2, 3).mean((1, 3)))
    across = min(int(opt["--across"]), len(shots))
    down = math.ceil(len(shots) / across)
    sheet = np.ones((down * h, across * w, 4), np.float32)
    for i, s in enumerate(shots):
        r, k = down - 1 - i // across, i % across
        sheet[r * h : (r + 1) * h, k * w : (k + 1) * w, :3] = s
    im = bpy.data.images.new("sheet", across * w, down * h)
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw, im.file_format = str(ROOT / f"out/preview/props_{opt['--out']}.png"), "PNG"
    im.save()
    print("wrote", im.filepath_raw, flush=True)


main()
