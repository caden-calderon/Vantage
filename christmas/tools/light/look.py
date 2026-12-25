# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""Puts the worked-out light together as the page would, colour x (electric + sky + sodium), and looks at it; beside the same view by Cycles if asked, with numbers.

usage: ~/.cache/vantage-agents/gpu uv run tools/light/look.py VIEW ... [--cycles] [--as LOT=ASSET] [--size 960x540] [--samples 64] [--gain 6] [--stand-ins] [--no-bulbs] [--white] [--far]
VIEW: street, yard, door, park, woods, above, or x,y,z>x,y,z@FOV in the page's axes, or LOT:x,y,z>x,y,z@FOV in a lot's own (x right as the house looks at the street, y up, z toward it).
Writes out/light/look/VIEW.png; with --cycles VIEW_both.png, ours on the left, and how far the two are apart, by what is seen. Bulbs are left out of that comparison. --white: everything as white as snow, to see the light alone. --far: beside the shapes for beyond 14 m.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from maps import AMBER, eye
from rays import CARD

from world import (
    KIND,
    KIT,
    LIGHT,
    NAMES,
    NIGHT,
    PALETTE,
    ROOT,
    SKY,
    SNOW,
    D,
    W,
    everything,
    land,
    lights,
)

wp.set_module_options({"enable_backward": False})
VIEWS = {"street": "couple:-14,1.7,17>4,1.6,2@62", "yard": "show:-4,1.6,11>1,1.4,0@60", "door": "show:0.5,1.6,5>-0.5,1.5,0@65", "park": "1,2.2,-3.5>9,3,8@65", "woods": "-6,2,72>-4,1.5,30@60", "above": "0,60,75>0,0,2@60"}


@wp.kernel
def cast(id: wp.uint64, eye_: wp.vec3, d: wp.array(dtype=wp.vec3), face: wp.array(dtype=int), uvt: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(id, eye_, d[i], 260.0)
    face[i] = -1
    if q.result:
        face[i] = q.face
        uvt[i] = wp.vec3(q.u, q.v, q.t)


def place(view: str, lots: dict) -> tuple[np.ndarray, np.ndarray, float]:
    lot, _, rest = VIEWS.get(view, view).rpartition(":")
    a, b = (np.array([float(v) for v in p.split(",")]) for p in re.split("[>@]", rest)[:2])
    fov = float(rest.partition("@")[2] or 60)
    if lot:
        o = lots[lot]
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
        a, b = (np.array([o["x"], o["y"], o["z"]]) + [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c] for p in (a, b))
    return a, b, fov


def bilinear(a: np.ndarray, x: np.ndarray, y: np.ndarray, wrap: bool) -> np.ndarray:
    """a at x across and y down, both in texels from the first one's middle."""
    h, w = a.shape[:2]
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - i)[:, None].astype(np.float32), (y - j)[:, None].astype(np.float32)
    at = (lambda v, n: v % n) if wrap else (lambda v, n: np.clip(v, 0, n - 1))
    b = a.reshape(h, w, -1)
    return (b[at(j, h), at(i, w)] * (1 - fx) + b[at(j, h), at(i + 1, w)] * fx) * (1 - fy) + (b[at(j + 1, h), at(i, w)] * (1 - fx) + b[at(j + 1, h), at(i + 1, w)] * fx) * fy


def png16(path: Path) -> tuple[bytes, int, int]:
    """The pictures house.py writes, all 16 bits of them."""
    import struct
    import zlib
    raw = path.read_bytes()
    w, h = struct.unpack(">II", raw[16:24])
    at, body = 8, b""
    while at < len(raw):
        n = struct.unpack(">I", raw[at : at + 4])[0]
        if raw[at + 4 : at + 8] == b"IDAT":
            body += raw[at + 8 : at + 8 + n]
        at += n + 12
    rows = np.frombuffer(zlib.decompress(body), np.uint8).reshape(h, w * 6 + 1)[:, 1:]
    return np.cumsum(rows, 0, dtype=np.uint8).tobytes(), h, w


def picture(name: str, part: str) -> list[np.ndarray] | None:
    note = LIGHT / f"{name}.json"
    if not note.exists():
        return None
    most, out = json.loads(note.read_text())["most"], []
    for which in "ab":
        if f"{part}_{which}" not in most:
            return None
        body, h, w = png16(LIGHT / f"{name}_{part}_{which}.png")
        v = np.frombuffer(body, ">u2").reshape(h, w, 3).astype(np.float32) / 65535
        out.append(v[::-1] ** 2 * np.array(most[f"{part}_{which}"], np.float32))
    return out


class Scene:
    """Everything near a view as one mesh, with what the page knows about each corner."""

    def __init__(self, placed: list, at: np.ndarray, reach: float = 85.0, switch: float = 14.0) -> None:
        g, a = np.load(LIGHT / "ground.npz"), np.load(LIGHT / "air.npz")
        self.ground, self.air, self.airsky = g["ground"].astype(np.float32), a["air"].astype(np.float32), a["sky"].astype(np.float32) / 255
        self.placed, self.parts, self.unlit = [], [], []
        cols: dict[str, list] = {k: [] for k in ("pos", "nrm", "tile", "light", "tint", "mat", "lit", "index", "owner")}
        pos, index = land(1)
        n = len(pos)
        for k, v in (("pos", pos), ("nrm", np.tile([0.0, 1, 0], (n, 1))), ("tile", pos[:, [0, 2]]), ("light", np.zeros((n, 2))), ("tint", np.full((n, 4), 0.5)), ("mat", np.zeros(n, int)), ("lit", np.zeros((n, 5))), ("index", index), ("owner", np.zeros(n, int))):
            cols[k].append(v)
        for p in placed:
            d = p.at - at
            shift = np.array([-W * np.round(d[0] / W), 0, -D * np.round(d[2] / D)])
            far = np.hypot(*(d + shift)[[0, 2]])
            house = p.thing < 0 and not p.tree
            if far > reach:
                continue
            part = "near" if far < switch + (8 if house else 0) else "far"
            m = p.parts[part if part in p.parts else "near"]
            q = len(m["pos"])
            lit = np.full((q, 5), np.nan)
            if p.thing >= 0:
                f = LIGHT / f"things/{p.thing:03d}_{p.asset}.npz"
                if f.exists() and part in (z := np.load(f)).files and len(z[part]) > m["corner"].max():
                    lit = z[part][m["corner"]].astype(np.float32)
                else:
                    self.unlit.append(p.asset)
            self.placed.append((p, part))
            for k, v in (("pos", p.put(m["pos"]) + shift), ("nrm", p.way(m["nrm"])), ("tile", m["tile"]), ("light", m.get("light", np.zeros((q, 2)))), ("tint", m["tint"] / 255.0), ("mat", m["mat"].astype(int)), ("lit", lit), ("index", m["index"].astype(int) + n),
                         ("owner", np.full(q, len(self.placed)))):
                cols[k].append(v)
            n += q
        self.c = {k: np.concatenate(v) for k, v in cols.items()}
        self.mesh = wp.Mesh(points=wp.array(self.c["pos"].astype(np.float32), dtype=wp.vec3, device=CARD), indices=wp.array(self.c["index"].astype(np.int32).ravel(), dtype=int, device=CARD), bvh_constructor="sah")
        self.white = False
        self.pictures: dict[tuple[str, str], list | None] = {}
        self.textures: dict[int, np.ndarray] = {}

    def texture(self, mat: int) -> np.ndarray:
        if mat not in self.textures:
            v = np.asarray(Image.open(KIT / f"tex/{NAMES[mat]}_c.png").convert("RGB").resize((256, 256), Image.BOX)) / 255.0
            self.textures[mat] = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
        return self.textures[mat]

    def shade(self, a: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Radiance as night.py has it, how far away, and what it is: 0 sky, 1 ground, 2 house, 3 thing, 4 tree, 9 shines by itself."""
        n = len(dirs)
        face, uvt = wp.zeros(n, dtype=int, device=CARD), wp.zeros(n, dtype=wp.vec3, device=CARD)
        wp.launch(cast, n, [self.mesh.id, wp.vec3(*map(float, a)), wp.array(dirs.astype(np.float32), dtype=wp.vec3, device=CARD)], [face, uvt], device=CARD)
        face, uvt, c = face.numpy(), uvt.numpy(), self.c
        out, far, what = np.tile(SKY * NIGHT, (n, 1)).astype(np.float32), np.full(n, 1e4, np.float32), np.zeros(n, int)
        hit = np.flatnonzero(face >= 0)
        tri = c["index"][face[hit]]
        w = np.c_[uvt[hit, 0], uvt[hit, 1], 1 - uvt[hit, 0] - uvt[hit, 1]].astype(np.float32)
        mix = lambda k: (c[k][tri] * w[..., None]).sum(1)
        p, tint, mat, owner, far[hit] = mix("pos"), mix("tint"), c["mat"][tri[:, 0]], c["owner"][tri[:, 0]], uvt[hit, 2]
        lit, tile = mix("lit").astype(np.float32), mix("tile")
        light = np.zeros((len(hit), 3), np.float32)
        five = lambda v: v[:, :3] + v[:, 3:4] * SKY + v[:, 4:5] * AMBER
        tone = np.full((len(hit), 3), SNOW, np.float32)
        for m in np.unique(mat[owner > 0]) if (owner > 0).any() and not self.white else ():
            k = (mat == m) & (owner > 0)
            size = PALETTE[NAMES[m]].metres
            tone[k] = bilinear(self.texture(m), tile[k, 0] / size * 256 - 0.5, -tile[k, 1] / size * 256 - 0.5, True) * tint[k, :3] * 2
        k = owner == 0
        light[k] = five(bilinear(self.ground, (p[k, 0] + W / 2) * 8 - 0.5, (p[k, 2] + D / 2) * 8 - 0.5, True))
        kinds = np.ones(len(hit), int)
        for o in np.unique(owner[owner > 0]):
            thing, part = self.placed[o - 1]
            k = owner == o
            if thing.thing >= 0 and not np.isnan(lit[k]).any():
                kinds[k], light[k] = 3, five(lit[k])
                continue
            got = None
            if thing.thing < 0 and not thing.tree:
                key = thing.asset, part
                if key not in self.pictures:
                    self.pictures[key] = picture(*key)
                got = self.pictures[key]
                if got is None:
                    self.unlit.append(thing.asset)
            if got:
                uv = mix("light")[k]
                e, b = (bilinear(v, uv[:, 0] * v.shape[1] - 0.5, uv[:, 1] * v.shape[0] - 0.5, False) for v in got)
                kinds[k], light[k] = 2, e + b[:, :1] * SKY + b[:, 1:2] * AMBER + b[:, 2:3] * np.array(json.loads((LIGHT / f"{thing.asset}.json").read_text())["television"])
            else:  # By the air round it, as trees are lit.
                x, y, z = ((p[k, 0] + W / 2) % W).astype(int), np.clip(((p[k, 1] + 1.2) / 0.6).astype(int), 0, 31), ((p[k, 2] + D / 2) % D).astype(int)
                v = self.air[y, z % int(D), x % int(W)]
                kinds[k], light[k] = 4, 0.5 * (v[:, :3] + v[:, 3:] * AMBER) + 0.6 * self.airsky[y, z % int(D), x % int(W)][:, None] * SKY
        shine = np.array([v in ("lit", "screen") for v in KIND])[mat] & (owner > 0)
        out[hit] = np.where(shine[:, None], tint[:, :3] * tint[:, 3:] * 8, tone * light * NIGHT)
        what[hit] = np.where(shine, 9, kinds)
        return out, far, what


def ways(a: np.ndarray, b: np.ndarray, fov: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    ahead = (b - a) / np.linalg.norm(b - a)
    right = np.cross(ahead, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    t = np.tan(np.radians(fov) / 2)
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, 1 - (np.arange(h) + 0.5) / h * 2)
    d = ahead + x[..., None] * t * right + y[..., None] * t * h / w * up
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3), np.stack([right, up, ahead])


def bulbs(img: np.ndarray, far: np.ndarray, lamps: list, a: np.ndarray, axes: np.ndarray, fov: float) -> None:
    """What the eye sees of the glass: a spark and a glow round it, held down so that red stays red. Only to judge pictures by."""
    h, w, _ = img.shape
    t = np.tan(np.radians(fov) / 2)
    glow = np.zeros_like(img)
    for one in lamps:
        if one.kind != "bulb":
            continue
        v = one.at - a
        v = axes @ (v - [W * np.round(v[0] / W), 0, D * np.round(v[2] / D)])
        if v[2] < 0.1:
            continue
        x, y, r = (v[0] / v[2] / t + 1) * w / 2, (1 - v[1] / v[2] / t * w / h) * h / 2, max(one.size / v[2] / t * w / 2, 0.8)
        if not (0 <= x < w and 0 <= y < h):
            continue
        reach = int(np.ceil(r)) + 1
        j, i = np.mgrid[max(0, int(y) - reach) : min(h, int(y) + reach + 1), max(0, int(x) - reach) : min(w, int(x) + reach + 1)]
        free = far[j, i] > np.linalg.norm(v) - 0.06
        k = np.clip(r + 0.5 - np.hypot(i + 0.5 - x, j + 0.5 - y), 0, 1) * free * min(1, (one.size / v[2] / t * w / 2 / 0.8) ** 1.2 + 0.25) * (1 - 0.7 * one.buried)
        c = one.rgb / one.rgb.max()
        glow[j, i] = np.maximum(glow[j, i], k[..., None] * c * 0.55 * (one.rgb.max() / 0.09) ** 0.3)
    img[:] = np.maximum(img, glow) + sum(ndimage.gaussian_filter(glow, (s, s, 0)) * f for s, f in ((2, 0.12), (8, 0.08), (24, 0.05)))


def reference(name: str, scene: Scene, lamps: list, a: np.ndarray, b: np.ndarray, fov: float, size: tuple[int, int], samples: int) -> np.ndarray:
    folder = LIGHT / "work/look"
    folder.mkdir(parents=True, exist_ok=True)
    pos, index = land(1)
    q = pos[index[:, 0]]
    index = index[np.maximum(np.abs(q[:, 0] - a[0]), np.abs(q[:, 2] - a[2])) < 80]
    used, back = np.unique(index, return_inverse=True)
    np.savez(folder / f"{name}_ground.npz", pos=pos[used], index=back.reshape(-1, 3))
    things = [{"asset": p.asset, "part": part if part in p.parts else "near", "x": p.at[0], "y": p.at[1], "z": p.at[2], "yaw": float(np.arctan2(p.turn[0, 2], p.turn[0, 0])), "scale": float(np.linalg.norm(p.turn[:, 0]))}
              for p, part in scene.placed if not p.stand_in]
    rows = [[*one.at, *((AMBER * one.rgb.max()) if one.kind == "sodium" else one.rgb * (1 - 0.5 * one.buried)), max(one.size, 0.012), 1.5 if one.kind == "sodium" else 0] for one in lamps]
    np.save(folder / f"{name}_lights.npy", np.array(rows, np.float64))
    job = {"ground": str(folder / f"{name}_ground.npz"), "things": things, "lights": str(folder / f"{name}_lights.npy"), "flat": True,
           "views": [{"from": a.tolist(), "to": b.tolist(), "fov": fov, "size": size, "samples": samples, "out": str(folder / name)}]}
    (folder / f"{name}.json").write_text(json.dumps(job))
    with (folder / f"{name}.log").open("w") as log:
        done = subprocess.run([str(ROOT / "tools/blender-gpu.sh"), "-b", "--factory-startup", "-P", str(ROOT / "tools/light/cycles.py"), "--", str(folder / f"{name}.json")], stdout=log, stderr=subprocess.STDOUT, check=False)
    if done.returncode or not (folder / f"{name}.npy").exists():
        raise SystemExit(f"Blender failed: {folder / name}.log")
    return np.load(folder / f"{name}.npy")


def compare(ours: np.ndarray, theirs: np.ndarray, what: np.ndarray, block: int = 12, whose: str = "Cycles") -> None:
    h, w = (n // block * block for n in ours.shape[:2])
    cut = lambda v: v[:h, :w].reshape(h // block, block, w // block, block, -1)
    for k, name in ((1, "ground"), (2, "houses"), (3, "things"), (4, "trees, by the air")):
        m = ndimage.binary_erosion(what == k, iterations=1)
        n = cut(m[..., None]).sum((1, 3))[..., 0]
        good = n > block * block * 0.4
        if good.sum() < 4:
            continue
        a, b = (cut(v * m[..., None]).sum((1, 3))[good] / n[good][:, None] for v in (ours, theirs))
        ya, yb = a.mean(1), b.mean(1)
        r = ya / np.maximum(yb, 1e-9)
        hue = np.abs(a / ya[:, None] - b / np.maximum(yb, 1e-9)[:, None]).max(1)
        print(f"  {name}: {good.sum()} patches; whole {ya.sum() / yb.sum():.2f} of {whose}, rgb {(a.sum(0) / b.sum(0)).round(2)}; patch by patch {np.percentile(r, [10, 50, 90]).round(2)}, within 15%: {(np.abs(r - 1) < 0.15).mean():.0%};"
              f" colour off by {np.median(hue):.2f} (median)", flush=True)


def main() -> None:
    args, opt, flags, views, swap = sys.argv[1:], {"--size": "960x540", "--samples": "64", "--gain": "6"}, set(), [], {}
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a == "--as":
            k, _, v = args.pop(0).partition("=")
            swap[k] = v
        elif a.startswith("--"):
            flags.add(a)
        else:
            views.append(a)
    placed = everything("--stand-ins" in flags, swap=swap)
    lamps = lights(placed)
    lots = {lot["name"]: lot for lot in json.loads((ROOT / "plan/plan.json").read_text())["lots"]}
    w, h = map(int, opt["--size"].split("x"))
    gain = float(opt["--gain"])
    (LIGHT / "look").mkdir(exist_ok=True)
    for v in views or ["street"]:
        t0 = time.time()
        a, b, fov = place(v, lots)
        name = v if v in VIEWS else re.sub(r"[^\w.-]+", "_", v)
        scene = Scene(placed, a)
        scene.white = "--white" in flags
        dirs, axes = ways(a, b, fov, w * 2, h * 2)
        out, far, what = scene.shade(a, dirs)
        half = lambda x: x.reshape(h, 2, w, 2, -1).mean((1, 3))
        ours, far, what = half(out), half(far)[..., 0], what.reshape(h * 2, w * 2)[::2, ::2]
        print(f"{name}: from {a.round(2)}, {time.time() - t0:.0f} s" + (f"; no light worked out yet for {', '.join(sorted(set(scene.unlit)))}" if scene.unlit else ""), flush=True)
        if "--far" in flags:  # The same with everything as from afar, against ours: what one would see change at 14 m.
            other = Scene(placed, a, switch=-99)
            other.white = scene.white
            distant, _, _ = other.shade(a, dirs)
            distant = half(distant)
            print("  as from afar, against near:")
            compare(distant, ours, what, 24, "near")
            Image.fromarray(np.concatenate([eye(ours, gain), eye(distant, gain)], 1)).save(LIGHT / f"look/{name}_far.png")
        if "--cycles" in flags:
            theirs = reference(name, scene, lamps, a, b, fov, (w, h), int(opt["--samples"]))
            compare(ours, theirs, what)
            Image.fromarray(np.concatenate([eye(ours, gain), eye(theirs, gain)], 1)).save(LIGHT / f"look/{name}_both.png")
        if "--no-bulbs" not in flags:
            bulbs(ours, far, lamps, a, axes, fov)
        Image.fromarray(eye(ours, gain)).save(LIGHT / f"look/{name}.png")


if __name__ == "__main__":
    main()
