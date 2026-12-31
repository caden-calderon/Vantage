# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pillow", "numba"]
# ///
"""Packs the plan, the assets and their light for the page.

usage: uv run tools/pack.py [world] [assets] [textures] [NAME ...]      everything without arguments; a NAME packs that asset again

Reads plan/, out/kit/*.npz (tools/kit/export.py), out/light/ (tools/light), out/kit/tex. Writes public/world/. What does not exist yet gets a stand-in, and is named.
A .crate is gzip over: length of the head (u32), the head as JSON {name: [type, [shape], first byte]}, then the arrays, each starting on 4 bytes.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path[:0] = [str(Path(__file__).resolve().parent / "kit"), str(Path(__file__).resolve().parent)]
import headroom
from layers import lifted
from palette import BULB, NUMBER, PALETTE, SIZE, strength

ROOT = Path(__file__).resolve().parents[1]
KIT, LIGHT, OUT = ROOT / "out/kit", ROOT / "out/light", ROOT / "public/world"
PLAN = json.loads((ROOT / "plan/plan.json").read_text())
W, D = PLAN["tile"]
KINDS, COLORS = list(SIZE), list(BULB)
LOTS = [lot["name"] for lot in PLAN["lots"]]
INSIDE = {f"{k}_in": k for k in sorted(LOTS, key=lambda n: ["ladder", "grandmother", "blue"].index(n) if n in ("ladder", "grandmother", "blue") else 3) if (KIT / f"{k}_in.npz").exists()}
"""Houses one can walk into have their inside as an asset of its own, in the same place, with light pictures of its own."""
HOUSES = [*LOTS, *INSIDE]
OUTSIDE = {"dark_in": 4.0}
"""How many times more of the night and the street lamps falls into a house than truly would: where nothing else is lit, one has to find the door."""
PARK = len(LOTS) + 1
MOVING: set[str] = {"train_engine", "train_car", "swing_seat", "swing_seat_snow", "sky_deer", "sky_sleigh", "record_lp", "eve_before", "eve_after", "eve_gift", "eve_parcels", "dark_glow", "back_ladder_earth", "back_dark_glow", *(f"{k}_spill" for k in LOTS), *(f"engineer_{k}" for k in ("engine", "tender", "boxcar", "gondola", "caboose", "star", "packet"))}
"""Drawn one by one, since they move."""
TYPES = {"uint8": "u8", "uint16": "u16", "uint32": "u32", "int8": "i8", "int16": "i16", "float32": "f32", "float16": "f16"}
missing: list[str] = []
STAMPS: dict[str, dict[str, str]] = json.loads(f.read_text()) if (f := LIGHT / "things.json").exists() else {}


def crate(path: Path, arrays: dict[str, np.ndarray], more: dict | None = None) -> None:
    head: dict = {"": more} if more else {}
    body, at = [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        head[name] = [TYPES[a.dtype.name], list(a.shape), at]
        b = a.tobytes()
        b += b"\0" * (-len(b) % 4)
        body.append(b)
        at += len(b)
    h = json.dumps(head, separators=(",", ":"), allow_nan=False).encode()
    h += b" " * (-len(h) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    whole(path, gzip.compress(len(h).to_bytes(4, "little") + h + b"".join(body), 9, mtime=0))


def whole(path: Path, b: bytes) -> None:
    """All at once: somebody may be loading the page just now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}")
    part.write_bytes(b)
    part.replace(path)


# --- Assets -----------------------------------------------------------------------------------------------------------------------------------------------------
def stand_in(name: str) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Something of about the right size where the real thing is still being made. Houses get walls, a roof under snow, lit windows and a string of bulbs."""
    tris: list[np.ndarray] = []
    mats: list[int] = []
    tints: list[tuple] = []

    def quad(a, b, c, d, mat, tint=(0.5, 0.5, 0.5, 0)):
        for t in ([a, b, c], [a, c, d]):
            t = np.array(t, float)
            if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9:
                tris.append(t)
                mats.append(NUMBER[mat])
                tints.append(tint)

    def box(lo, hi, mat, tint=(0.5, 0.5, 0.5, 0)):
        (a, b, c), (d, e, f) = lo, hi
        v = [(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)]
        for q in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)):
            quad(*(v[i] for i in q), mat, tint)

    info = {"name": name, "bulbs": [], "lamps": [], "solids": [], "sounds": [], "rooms": []}
    if name in LOTS:
        i = LOTS.index(name)
        rng = np.random.default_rng(i)
        w, d, h = 7.0, 8.2, (2.9, 4.1, 5.6)[i % 3]
        box((-w, 0, 0), (w, d, h), ("siding", "brick", "siding_wide")[i % 3], (*rng.uniform(0.35, 0.6, 3), 0))
        r = h + 2.0
        for t, m in ((0.0, "shingle"), (0.16, "snow")):
            a, b = (-w - 0.3, -0.5, h - 0.15 + t), (w + 0.3, -0.5, h - 0.15 + t)
            c, e = (w + 0.3, d / 2, r + t), (-w - 0.3, d / 2, r + t)
            f, g = (w + 0.3, d + 0.5, h - 0.15 + t), (-w - 0.3, d + 0.5, h - 0.15 + t)
            quad(a, b, c, e, m)
            quad(e, c, f, g, m)
        quad((w, 0, h), (w, d, h), (w, d / 2, r), (w, d / 2, r), "siding")
        quad((-w, d, h), (-w, 0, h), (-w, d / 2, r), (-w, d / 2, r), "siding")
        if name != "dark":
            for x in (-4.6, -1.0, 3.4):
                quad((x - 0.6, -0.03, 0.9), (x + 0.6, -0.03, 0.9), (x + 0.6, -0.03, 2.2), (x - 0.6, -0.03, 2.2), "lit", (1.0, 0.42, 0.1, 0.06))
                info["lamps"].append({"kind": "table", "at": [x, -0.4, 1.5], "color": [1, 0.42, 0.1], "much": 0.05, "size": 0.3, "room": ""})
            order = ("blue",) if name == "blue" else ("red", "green") if name == "couple" else ("white",) if name in ("icicles", "candles") else ("red", "blue", "green", "orange", "amber")
            for k, x in enumerate(np.arange(-w, w, 0.305)):
                info["bulbs"].append({"kind": "c9", "color": order[k % len(order)], "at": [float(x), -0.55, h - 0.2 - 0.02 * abs(np.sin(x * 2.1))], "dir": [0.0, -0.3, -0.95], "string": 0, "dead": bool(rng.uniform() < 0.03), "blink": 0,
                                      "buried": 0, "clear": False})
        info["solids"].append({"poly": [[-w, 0], [w, 0], [w, d], [-w, d]], "top": 9})
    elif name == "great_spruce" or name.split("_")[0] in ("spruce", "maple", "birch", "snag", "sapling"):
        big = 15.0 if name == "great_spruce" else 10.0
        if "spruce" in name:
            for k in range(6):
                z0, z1, r0 = big * (0.08 + 0.14 * k), big * (0.08 + 0.14 * k + 0.3), big * 0.24 * (1 - k / 6.6)
                for s in range(9):
                    a, b = s / 9 * 6.2832, (s + 1) / 9 * 6.2832
                    quad((r0 * np.cos(a), r0 * np.sin(a), z0), (r0 * np.cos(b), r0 * np.sin(b), z0), (0, 0, z1), (0, 0, z1), "snow" if s % 3 else "needles")
        else:
            box((-0.16, -0.16, 0), (0.16, 0.16, big * 0.9), "bark_maple")
        if name == "great_spruce":
            rng = np.random.default_rng(9)
            for k in range(620):
                t = (k / 620) ** 0.8
                a, z = k * 0.42, big * (0.1 + 0.85 * t)
                r = big * 0.25 * (1 - t) + 0.15
                info["bulbs"].append({"kind": "c9", "color": ("red", "blue", "green", "orange", "amber")[k % 5], "at": [float(r * np.cos(a)), float(r * np.sin(a)), float(z)], "dir": [0, 0, -1.0], "string": 0, "dead": False, "blink": 0,
                                      "buried": float(rng.uniform() < 0.25) * 0.6, "clear": False})
        info["solids"].append({"at": [0, 0], "r": 0.9 if "spruce" in name else 0.25, "top": 9})
    elif name == "streetlamp":
        box((-0.13, -0.13, 0), (0.13, 0.13, 8.2), "wood_raw")
        box((-0.2, -2.2, 8.0), (0.2, -1.5, 8.2), "metal")
        info["lamps"].append({"kind": "sodium", "at": [0, -1.9, 7.9], "color": [1, 0.26, 0], "much": 11.5, "size": 0.15, "room": ""})
        info["solids"].append({"at": [0, 0], "r": 0.2, "top": 9})
    else:
        size = {"van": (0.95, 2.4, 1.7), "wagon": (0.9, 2.4, 1.4), "pickup": (0.95, 2.6, 1.7), "hut": (2, 1.5, 2.6)}.get(name, (0.9, 2.3, 1.4) if name.startswith("sedan") else (0.25, 0.2, 0.9))
        box((-size[0], -size[1], 0), size, "paint")
        info["solids"].append({"poly": [[-size[0], -size[1]], [size[0], -size[1]], [size[0], size[1]], [-size[0], size[1]]], "top": size[2]})
    p = np.array(tris).reshape(-1, 3)
    f = p.reshape(-1, 3, 3)
    n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    up = np.where(np.abs(n[:, 2:3]) < 0.99, [[0, 0, 1.0]], [[0, 1.0, 0]])
    u = np.cross(up, n)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    uv = np.stack([(f * u[:, None]).sum(-1), (f * v[:, None]).sum(-1)], -1).reshape(-1, 2)
    part = {"pos": p.astype(np.float32), "nrm": np.repeat(n, 3, 0).astype(np.float32), "tile": uv.astype(np.float32), "tint": np.repeat(np.round(np.array(tints) * 255), 3, 0).astype(np.uint8),
            "mat": np.repeat(np.array(mats), 3).astype(np.uint8), "index": np.arange(len(p), dtype=np.uint32).reshape(-1, 3), "corner": np.arange(len(p), dtype=np.uint32)}
    missing.append(name)
    return {"near": part, "far": part}, info


cache: dict[str, tuple] = {}
BUILT: dict[str, str] = {}


def apart(name: str, near: dict[str, np.ndarray], stamp: str, info: dict) -> np.ndarray:
    """Its points, with labels, drawings and stains lifted a millimetre off what they lie on (tools/layers.py), or rounding and distance would let the two take turns. Kept in out/apart, since a house takes half a minute."""
    boxes = [(q["lo"], q["hi"]) for q in info.get("pieces", [])]
    mark = hashlib.sha1((stamp + json.dumps(boxes) + hashlib.sha1((ROOT / "tools/layers.py").read_bytes()).hexdigest()).encode()).hexdigest()[:16]
    kept = ROOT / "out/apart" / f"{name}.npz"
    if kept.exists() and str((z := np.load(kept))["mark"]) == mark:
        return z["pos"]
    pos, moved = lifted(near["pos"], near["index"], np.array(list(PALETTE))[near["mat"]], near["tint"].astype(float), boxes)
    pos = pos.astype(near["pos"].dtype)
    kept.parent.mkdir(exist_ok=True)
    new = kept.with_name(f"{name}.{os.getpid()}.npz")
    np.savez(new, pos=pos, mark=mark)
    new.replace(kept)
    if moved:
        print(f"{name}: {moved} points lifted off what they lay on")
    return pos


def asset(name: str) -> tuple[dict[str, dict[str, np.ndarray]], dict, dict[str, str]]:
    """Its parts, what is known of it, and a stamp of each part's shape, by which light knows what it was worked out for."""
    if name not in cache:
        f = KIT / f"{name}.npz"
        if f.exists():
            z = np.load(f)
            parts: dict[str, dict[str, np.ndarray]] = {}
            for k in z.files:
                part, _, what = k.partition("_")
                parts.setdefault(part, {})[what] = z[k]
            stamp = {part: hashlib.sha1(a["pos"].tobytes() + a["corner"].tobytes()).hexdigest()[:16] for part, a in parts.items()}
            info = json.loads((KIT / f"{name}.json").read_text())
            if "near" in parts:
                parts["near"]["pos"] = apart(name, parts["near"], stamp["near"], info)
                # Light knows a shape by its stamp, and the baker sees it lifted: this leads back to what it was built as.
                BUILT[hashlib.sha1(parts["near"]["pos"].tobytes() + parts["near"]["corner"].tobytes()).hexdigest()[:16]] = stamp["near"]
            cache[name] = parts, info, stamp
        else:
            cache[name] = (*stand_in(name), {})
    return cache[name]


def page(p: np.ndarray) -> np.ndarray:
    """Blender's axes to the page's."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def turn(yaw: float, scale: float = 1) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) * scale


@numba.njit(cache=__name__ == "__main__")  # tools/light/world.py runs this text under another name, and must not leave its cache here
def tipsify(index: np.ndarray, count: int, room: int = 16) -> np.ndarray:
    """Sander, Nehab and Barczak 2007: fans round one corner after another, preferring corners the card still remembers."""
    tris = len(index) // 3
    live = np.zeros(count, np.int32)
    for v in index:
        live[v] += 1
    start = np.zeros(count + 1, np.int32)
    start[1:] = np.cumsum(live)
    fill, around = start[:-1].copy(), np.empty(len(index), np.int32)
    for i, v in enumerate(index):
        around[fill[v]] = i // 3
        fill[v] += 1
    stamp, done, out = np.zeros(count, np.int32), np.zeros(tris, np.bool_), np.empty_like(index)
    dead, depth = np.empty(len(index) + 1, np.int32), 0
    fan, time, cursor, n = 0, room + 1, 0, 0
    while fan >= 0:
        lo = depth
        for k in range(start[fan], start[fan + 1]):
            t = around[k]
            if done[t]:
                continue
            done[t] = True
            for v in index[t * 3 : t * 3 + 3]:
                out[n] = v
                n += 1
                dead[depth] = v
                depth += 1
                live[v] -= 1
                if time - stamp[v] > room:
                    stamp[v] = time
                    time += 1
        best, most = -1, -1
        for v in dead[lo:depth]:
            if live[v] > 0:
                rank = time - stamp[v] if time - stamp[v] + 2 * live[v] <= room else 0
                if rank > most:
                    best, most = v, rank
        if best < 0:
            while depth > 0 and best < 0:
                depth -= 1
                if live[dead[depth]] > 0:
                    best = dead[depth]
            while best < 0 and cursor < count:
                if live[cursor] > 0:
                    best = cursor
                cursor += 1
        fan = best
    return out


def order(index: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles in an order kind to the card, and corners in the order they are first needed: (index, which old corner each new one is)."""
    flat = np.ascontiguousarray(index.reshape(-1), np.uint32)
    out = tipsify(flat, count)
    used, first = np.unique(out, return_index=True)
    old = used[np.argsort(first)]
    back = np.empty(count, np.uint32)
    back[old] = np.arange(len(old), dtype=np.uint32)
    return back[out], old


def shape(parts: list[dict[str, np.ndarray]], name: str) -> tuple[dict[str, np.ndarray], dict]:
    """One mesh for the page out of parts already in the page's axes. Positions, coordinates and light coordinates are whole numbers over their range."""
    at, joined = 0, []
    for p in parts:
        joined.append(p["index"] + at)
        at += len(p["pos"])
    get = lambda k: np.concatenate([p[k] for p in parts])
    index, old = order(np.concatenate(joined), at)
    pos, tile = get("pos")[old], get("tile")[old]
    lo, hi = pos.min(0), np.maximum(pos.max(0), pos.min(0) + 1e-3)
    tl, th = tile.min(0), np.maximum(tile.max(0), tile.min(0) + 1e-3)
    fit = lambda v, a, b: np.round((v - a) / (b - a) * 65535).astype(np.uint16)
    place = np.zeros((len(old), 4), np.uint16)
    place[:, :3], place[:, 3] = fit(pos, lo, hi), get("mat")[old]
    uv = np.zeros((len(old), 4), np.uint16)
    uv[:, :2] = fit(tile, tl, th)
    if all("light" in p for p in parts):
        # Pictures come with their top row first, v = 1.
        uv[:, 2:] = np.round(np.clip(get("light")[old] * [1, -1] + [0, 1], 0, 1) * 65535)
    nrm = np.zeros((len(old), 4), np.int8)
    nrm[:, :3] = np.round(get("nrm")[old] * 127)
    out = {f"{name}_place": place, f"{name}_uv": uv, f"{name}_nrm": nrm, f"{name}_tint": get("tint")[old], f"{name}_index": index.astype(np.uint32 if len(old) > 65535 else np.uint16)}
    if all("glow" in p for p in parts):
        g = get("glow")[old]
        out[f"{name}_glow"], out[f"{name}_glow2"] = g[:, :4], np.pad(g[:, 4:], ((0, 0), (0, 4 - (g.shape[1] - 4))))
    return out, {"lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(), "tile": [*tl.round(4).tolist(), *th.round(4).tolist()], "triangles": len(index) // 3}


SODIUM = (7.0, 1.82, 0.14)
GLOW = 4.0
"""The most that light on a prop's corner can hold, in table lamps on a white surface a metre off; stored as a root in a byte."""


def placed(part: dict[str, np.ndarray], m: np.ndarray, at: np.ndarray, glow: np.ndarray | None = None) -> dict[str, np.ndarray]:
    out = dict(part)
    out["pos"] = page(part["pos"].astype(np.float64)) @ m.T + at
    r = m / np.linalg.norm(m[:, 0])
    out["nrm"] = page(part["nrm"].astype(np.float64)) @ r.T
    if glow is not None:
        out["glow"] = glow
    return out


def glazed(p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Window glass: where each corner lies in its own sash, 0 to 1 both ways, and in the tint how wide and tall that is, in quarters of 4 m. For frost, which grows from the edges."""
    n, index = len(p["pos"]), p["index"]
    link = coo_matrix((np.ones(len(index) * 2), (np.r_[index[:, 0], index[:, 1]], np.r_[index[:, 1], index[:, 2]])), (n, n))
    _, piece = connected_components(link, directed=False)
    side = np.stack([-p["nrm"][:, 2], p["nrm"][:, 0]], -1)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    uv = np.stack([(p["pos"][:, [0, 2]] * side).sum(-1), p["pos"][:, 1]], -1)
    lo, hi = np.full((piece.max() + 1, 2), 1e9), np.full((piece.max() + 1, 2), -1e9)
    np.minimum.at(lo, piece, uv)
    np.maximum.at(hi, piece, uv)
    size = np.maximum(hi - lo, 1e-3)
    tint = np.zeros((n, 4), np.uint8)
    tint[:, :2] = np.clip(np.round(size[piece] / 4 * 255), 1, 255)
    tint[:, 2] = piece * 37 % 256
    # `shape` turns the second round, as pictures want it.
    at = (uv - lo[piece]) / size[piece]
    return p | {"light": np.stack([at[:, 0], 1 - at[:, 1]], -1), "tint": tint}


def nearest_lot(x: float, z: float) -> int:
    return int(np.argmin([np.hypot(lot["x"] - x, lot["z"] - z) for lot in PLAN["lots"]]))


def circuit(t: dict) -> int:
    """Whose fuse box it hangs on: 1 to 13 the houses, 14 the park, 15 to 19 the street lamps, 20 the little tree in the woods."""
    if t["asset"] == "streetlamp":
        return PARK + 1 + [o for o in PLAN["things"] if o["asset"] == "streetlamp"].index(t)
    if t["asset"] == "little_spruce" or t["asset"].startswith("paper_light"):  # on nobody's
        return PARK + 6
    return LOTS.index(t["lot"]) + 1 if t.get("lot") else PARK


def everything() -> list[tuple[dict, int, bool]]:
    """All that is placed: (thing, circuit, whether it is drawn as a tree)."""
    houses = [{"asset": lot["name"], "x": lot["x"], "y": lot["y"], "z": lot["z"], "yaw": lot["yaw"], "scale": 1.0, "lot": lot["name"]} for lot in PLAN["lots"]]
    houses += [{**houses[LOTS.index(lot)], "asset": name} for name, lot in INSIDE.items()]
    return [(t, circuit(t), False) for t in [*houses, *PLAN["things"]]] + [({**t, "asset": t["kind"]}, PARK, True) for t in PLAN["trees"]]


def spot(t: dict) -> str:
    """As in tools/light/world.py: what its light is filed under."""
    return f"{t['asset']}_{t['x']:.2f}_{t['z']:.2f}_{t['yaw']:.2f}"


def corner_light(i: int, name: str, part: str, corners: np.ndarray) -> np.ndarray:
    """Light on a prop's corners as tools/light/things.py left it, or an even glow."""
    f = LIGHT / "things" / f"{(at := spot(PLAN['things'][i]))}.npz"
    if f.exists():
        z = np.load(f)
        if part in z.files:
            v = z[part]
            if STAMPS.get(at, {}).get(part) != asset(name)[2].get(part):
                # The shape has changed since: the thing's mean light will do until it is worked out anew.
                missing.append(f"light of {name} {i}")
                v = np.tile(v[v.any(1)].mean(0), (corners.max() + 1, 1))
            v = v[corners]
            return np.round(np.sqrt(np.clip(v / np.array([GLOW, GLOW, GLOW, 1, GLOW]), 0, 1)) * 255).astype(np.uint8)
    missing.append(f"light of {name} {i}, never worked out")
    return np.tile(np.array([30, 18, 12, 200, 20], np.uint8), (len(corners), 1))


def picture(path: Path, a: np.ndarray, quality: int) -> None:
    b = io.BytesIO()
    Image.fromarray(a).save(b, "AVIF", quality=quality, subsampling="4:4:4", speed=5)
    whole(path, b.getvalue())


def deep(path: Path) -> np.ndarray:
    """A PNG of 16 bits a channel, which PIL cannot read."""
    b = path.read_bytes()
    at, idat, (w, h) = 8, b"", (0, 0)
    while at < len(b):
        n, kind = int.from_bytes(b[at : at + 4]), b[at + 4 : at + 8]
        if kind == b"IHDR":
            w, h = int.from_bytes(b[at + 8 : at + 12]), int.from_bytes(b[at + 12 : at + 16])
        elif kind == b"IDAT":
            idat += b[at + 8 : at + 8 + n]
        at += n + 12
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 6)
    return unfilter(raw[:, 0].copy(), raw[:, 1:].copy()).reshape(h, w, 3, 2) @ np.array([256, 1])


@numba.njit(cache=__name__ == "__main__")  # tools/light/world.py runs this text under another name, and must not leave its cache here
def unfilter(kinds: np.ndarray, rows: np.ndarray) -> np.ndarray:
    h, n = rows.shape
    for y in range(h):
        for x in range(n):
            a = int(rows[y, x - 6]) if x >= 6 else 0
            b = int(rows[y - 1, x]) if y else 0
            c = int(rows[y - 1, x - 6]) if y and x >= 6 else 0
            k = kinds[y]
            if k == 1:
                add = a
            elif k == 2:
                add = b
            elif k == 3:
                add = (a + b) // 2
            elif k == 4:
                p = a + b - c
                add = a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else b if abs(p - b) <= abs(p - c) else c
            else:
                add = 0
            rows[y, x] = (int(rows[y, x]) + add) & 255
    return rows


STEPS, STOPS = {"a": 16, "b": 8}, 16.0
"""Texels of a light picture along a side that share one measure (the second picture is half the size, and has as many), and how many stops the measures reach down from the brightest."""


def measured(root: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """A light picture (roots, 16 bits) for a card that knows 8: each neighbourhood is stored against its own brightest spot, or a dim room of a house with one bright lamp would have ten steps
    of light in all and show them as blotches. Gives the picture and the measures (logs, a byte each), which the page reads smoothed, just as they are here."""
    v = (root.astype(np.float32) / 65535) ** 2
    n = v.shape[0] // step
    top = v.reshape(n, step, n, step, 3).max((1, 3))
    # Whatever lies between four measures must be no brighter than any mix of them.
    top = ndimage.maximum_filter(top, (3, 3, 1), mode="nearest")
    code = np.ceil((1 + np.log2(np.maximum(top, 2.0**-STOPS)) / STOPS) * 255).astype(np.uint8)
    at = (np.arange(v.shape[0]) + 0.5) / step - 0.5
    low = np.floor(at).astype(int)
    f = (at - low).astype(np.float32)
    a, b = np.clip(low, 0, n - 1), np.clip(low + 1, 0, n - 1)
    c = code.astype(np.float32) / 255
    rows = c[a] * (1 - f)[:, None, None] + c[b] * f[:, None, None]
    out = np.empty(v.shape, np.uint8)
    for k in range(0, v.shape[0], 256):  # a slice at a time: at 4096 the whole would take a gigabyte
        r = rows[k : k + 256]
        smooth = r[:, a] * (1 - f)[None, :, None] + r[:, b] * f[None, :, None]
        out[k : k + 256] = np.round(np.sqrt(np.clip(v[k : k + 256] / 2 ** ((smooth - 1) * STOPS), 0, 1)) * 255)
    return out, np.pad(code, ((0, 0), (0, 0), (0, 1)))


def fresh(name: str) -> bool:
    """Whether what lies packed of an asset is newer than everything it is made of."""
    out = OUT / f"{name}.crate"
    of = [KIT / f"{name}.npz", KIT / f"{name}.json", LIGHT / f"{name}.json", ROOT / "tools/kit/palette.py", *LIGHT.glob(f"{name}_near_*.png"), *LIGHT.glob(f"{name}_far_*.png")]
    return out.exists() and all(f.stat().st_mtime < out.stat().st_mtime for f in of if f.exists())


def assets(names: list[str]) -> None:
    things = PLAN["things"]
    # A house alone in its own axes, with its own pictures of light.
    for house in HOUSES:
        lot = {"name": house}
        if (names and house not in names) or (not names and fresh(house)):
            continue
        parts, _, stamp = asset(house)
        arrays, heads = {}, {}
        for part, p in parts.items():
            a, heads[part] = shape([glazed(placed(p, np.eye(3), np.zeros(3))) if part == "pane" else placed(p, np.eye(3), np.zeros(3))], part)
            arrays |= a
        f = LIGHT / f"{lot['name']}.json"
        baked = None
        if f.exists() and all((LIGHT / f"{lot['name']}_{p}_{w}.png").exists() for p in ("near", "far") for w in "ab") and (KIT / f"{lot['name']}.npz").exists():
            known = json.loads(f.read_text())
            most = known["most"]
            if any(known.get("hash", {}).get(p) != stamp[p] for p in ("near", "far")):
                missing.append(f"light of {lot['name']}, which has changed since")
            for p in ("near", "far"):
                most[f"{p}_b"] = [v * OUTSIDE.get(house, 1.0) for v in most[f"{p}_b"]]
            baked = {p: {w: most[f"{p}_{w}"] for w in "ab"} for p in ("near", "far")} | ({"flames": True} if known.get("flames") else {})  # fires and candles kept apart from the lamps, see house.py
            for p in ("near", "far"):
                for w in "ab":
                    source, out = LIGHT / f"{lot['name']}_{p}_{w}.png", OUT / f"{lot['name']}_{p}_{w}.avif"
                    # Pictures take most of the time, and most have not changed.
                    kept = LIGHT / f"measure_{lot['name']}_{p}_{w}_{STEPS[w]}_{STOPS:.0f}.npy"
                    if not out.exists() or not kept.exists() or min(out.stat().st_mtime, kept.stat().st_mtime) < source.stat().st_mtime:
                        small, measure = measured(deep(source), STEPS[w])
                        picture(out, small, 80)
                        np.save(kept, measure)
                    arrays[f"measure_{p}_{w}"] = np.load(kept)
        else:
            missing.append(f"light of {lot['name']}")
        crate(OUT / f"{lot['name']}.crate", arrays, {"parts": heads, "baked": baked})
    # Whatever stands about, gathered by the lot it stands on or nearest to: drawn in one go, since the light on each is its own anyway.
    groups: dict[int, list[int]] = {}
    for i, t in enumerate(things):
        if t["asset"] in MOVING:
            continue
        if t["asset"] == "great_spruce":
            groups[len(LOTS) + 1] = [i]
            continue
        if t["asset"] == "little_spruce":
            groups[len(LOTS) + 2] = [i]
            continue
        groups.setdefault(LOTS.index(t["lot"]) if t.get("lot") else nearest_lot(t["x"], t["z"]) if t["asset"] in ("streetlamp", "hydrant") else len(LOTS), []).append(i)
    for g, members in groups.items():
        if names and not any(things[i]["asset"] in names for i in members):
            continue
        origin = np.array([PLAN["lots"][g]["x"], 0, PLAN["lots"][g]["z"]]) if g < len(LOTS) else np.zeros(3)
        arrays, heads = {}, {}
        for part in ("near", "far"):
            some = []
            for i in members:
                t = things[i]
                parts, *_ = asset(t["asset"])
                p = parts.get(part, parts["near"])
                some.append(placed(p, turn(t["yaw"], t["scale"]), np.array([t["x"], t["y"], t["z"]]) - origin, corner_light(i, t["asset"], part, p["corner"])))
            a, heads[part] = shape(some, part)
            arrays |= a
        glass = [glazed(placed(asset(t["asset"])[0]["pane"], turn(t["yaw"], t["scale"]), np.array([t["x"], t["y"], t["z"]]) - origin)) for t in (things[i] for i in members) if "pane" in asset(t["asset"])[0]]
        if glass:
            a, heads["pane"] = shape(glass, "pane")
            arrays |= a
        crate(OUT / f"yard_{g}.crate", arrays, {"parts": heads, "origin": origin.tolist(), "swap": 34 if g > len(LOTS) else 17})
    for name in sorted({t["kind"] for t in PLAN["trees"]} | {m for m in MOVING if (KIT / f"{m}.npz").exists()}):
        if (names and name not in names) or (not names and fresh(name)):
            continue
        parts, *_ = asset(name)
        arrays, heads = {}, {}
        for part, p in parts.items():
            a, heads[part] = shape([placed(p, np.eye(3), np.zeros(3))], part)
            arrays |= a
        crate(OUT / f"{name}.crate", arrays, {"parts": heads})


# --- The world --------------------------------------------------------------------------------------------------------------------------------------------------
# What steams in the cold, by asset: across, back, up, and how large a cloud (under 0.35 it is steam and not smoke; it stands about four times as high as this).
STEAM = {"manhole": [(0.03, -0.03, 0.08, 0.34)], "dinner_step": [(0.813, -0.845, 1.03, 0.2)], "show_chair": [(-0.33, -0.33, 0.07, 0.08)], "icicles_step": [(0.30, -1.761, 0.65, 0.08)]}


def light_at(name: str, at: list[float]) -> list[float] | None:
    """The light that falls from above on whatever is put down there (Blender's axes), read off the pictures of what is under it: lamps as r, g, b, then sky, sodium, television."""
    f = LIGHT / f"{name}.json"
    if not f.exists() or not all((LIGHT / f"{name}_near_{w}.png").exists() for w in "ab"):
        missing.append(f"light for what lies in {name}")
        return None
    most, p = json.loads(f.read_text())["most"], asset(name)[0]["near"]
    v, uv, spot = page(p["pos"][p["index"]]), p["light"][p["index"]], page(np.array(at, float))
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    n = np.cross(b - a, c - a)
    flat = n[:, 1] > 0.8 * np.linalg.norm(n, axis=1)
    a, b, c, uv, n = a[flat], b[flat], c[flat], uv[flat], n[flat]
    got = []
    maps = {w: (deep(LIGHT / f"{name}_near_{w}.png") / 65535) ** 2 * np.array(most[f"near_{w}"]) for w in "ab"}
    for dx, dz in ((0, 0), (0.07, 0), (-0.07, 0), (0, 0.07), (0, -0.07), (0.05, 0.05), (-0.05, -0.05), (0.05, -0.05), (-0.05, 0.05)):
        x, z = spot[0] + dx, spot[2] + dz
        side = lambda p0, p1, x=x, z=z: (p1[:, 2] - p0[:, 2]) * (x - p0[:, 0]) - (p1[:, 0] - p0[:, 0]) * (z - p0[:, 2])
        k = np.stack([side(b, c), side(c, a), side(a, b)], -1)
        k = k / np.where(np.abs(k.sum(1, keepdims=True)) < 1e-12, 1e-12, k.sum(1, keepdims=True))
        y = (k * np.stack([a[:, 1], b[:, 1], c[:, 1]], -1)).sum(1)
        inside = (k > -1e-6).all(1) & (y < spot[1] + 0.03) & (y > spot[1] - 0.12)
        if inside.any():
            i = int(np.flatnonzero(inside)[np.argmax(y[inside])])
            u = (k[i] @ uv[i])
            got.append(np.r_[[m[min(int((1 - u[1]) * len(m)), len(m) - 1), min(int(u[0] * len(m)), len(m) - 1)] for m in maps.values()]].ravel())
    if not got:
        missing.append(f"ground under what lies in {name}")
        return None
    return [round(float(q), 5) for q in np.median(got, 0)]


def rough_light(bulbs: np.ndarray, power: np.ndarray, lamps: list, height: np.ndarray) -> dict[str, np.ndarray]:
    """Until tools/light/air.py has been: every light straight and without shade, on 1 m."""
    x, z = np.meshgrid(np.arange(W) + 0.5 - W / 2, np.arange(D) + 0.5 - D / 2)
    g = ndimage.zoom(height, 0.25, order=1)
    ground, air = np.zeros((int(D), int(W), 5), np.float32), np.zeros((32, int(D), int(W), 4), np.float32)
    ground[..., 3] = 1
    flat = [(b, p, False) for b, p in zip(bulbs, power)] + [(np.array(at), np.array(p), s) for at, p, s in lamps]
    share = np.zeros((int(D), int(W), PARK + 8), np.float32)
    for at, p, sodium in flat:
        r = 40 if sodium else 22
        i, j = int(at[0] + W / 2), int(at[2] + D / 2)
        ii, jj = np.arange(i - r, i + r + 1) % int(W), np.arange(j - r, j + r + 1) % int(D)
        s = np.ix_(jj, ii)
        dx, dz = (x[s] - at[0] + W / 2) % W - W / 2, (z[s] - at[2] + D / 2) % D - D / 2
        dy = at[1] - g[s]
        d2 = dx * dx + dz * dz + dy * dy + 0.15
        e = np.clip(dy, 0.02, None) / d2**1.5 / (4 * np.pi) * np.clip(1 - (dx * dx + dz * dz) / r**2, 0, 1)
        if sodium:
            ground[s + (4,)] += e * p.max()
        else:
            ground[s] += np.concatenate([e[..., None] * p, np.zeros((*e.shape, 2))], -1)
        for k in range(32):
            dy = at[1] - (-1.2 + (k + 0.5) * 0.6)
            f = 1 / (dx * dx + dz * dz + dy * dy + 0.6) / (4 * np.pi) * np.clip(1 - (dx * dx + dz * dz) / r**2, 0, 1)
            if sodium:
                f = f * np.clip(0.15 + 1.2 * dy / np.sqrt(dx * dx + dz * dz + dy * dy + 0.1), 0, 1)
                air[k][s + (3,)] += f * p.max()
            else:
                air[k][s] += np.concatenate([f[..., None] * p, np.zeros((*f.shape, 1))], -1)
    del share
    missing.append("ground and air light")
    return {"ground": np.repeat(np.repeat(ground, 8, 0), 8, 1), "air": air}


def headrooms(height: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """By house and storey: how near a visitor's eyes are to something, wherever he stands."""

    def one(k: int) -> list[tuple[int, int, np.ndarray]]:
        lot = PLAN["lots"][k]
        names = [n for n in (lot["name"], f"{lot['name']}_in") if (KIT / f"{n}.npz").exists()]
        kept, asked = ROOT / f"out/headroom/{lot['name']}.npz", [KIT / f"{n}.npz" for n in names] + [ROOT / "plan/ground.npy", Path(headroom.__file__)]
        if kept.exists() and all(kept.stat().st_mtime > f.stat().st_mtime for f in asked):
            d = np.load(kept)
            return [(k, int(u[1:]), d[u]) for u in d.files]
        floors = [f for n in names for f in json.loads((KIT / f"{n}.json").read_text()).get("floors", [])]
        y, x = np.meshgrid(headroom.Y[0] + headroom.CELL * (np.arange(headroom.SHAPE[0]) + 0.5), headroom.X[0] + headroom.CELL * (np.arange(headroom.SHAPE[1]) + 0.5), indexing="ij")
        c, s = np.cos(lot["yaw"]), np.sin(lot["yaw"])
        gx, gz = lot["x"] + x * c - y * s, lot["z"] - x * s - y * c
        n, m = height.shape
        ground = ndimage.map_coordinates(height, [(gz + D / 2) / D * n - 0.5, (gx + W / 2) / W * m - 0.5], order=1, mode="grid-wrap") - lot["y"]
        made = headroom.rooms(KIT, names, floors, ground, [(q["lo"], q["hi"]) for n in names for q in json.loads((KIT / f"{n}.json").read_text()).get("pieces", [])])
        kept.parent.mkdir(exist_ok=True)
        np.savez_compressed(kept, **{f"s{int(up)}": far for up, far in made})
        return [(k, int(up), far) for up, far in made]

    with ThreadPoolExecutor(6) as pool:
        return [r for some in pool.map(one, range(len(LOTS))) for r in some]


def doable(asked: str, known: set[str]) -> bool:
    """Whether a deed, `HOUSE/deed` of another house, `been:HOUSE`, `lit:HOUSE` or `flown` can ever come true. A house that is not built yet is believed, loudly."""
    what, _, whose = asked.partition(":")
    if whose:
        return what in ("been", "lit") and whose in LOTS
    house, _, deed = asked.partition("/")
    if not deed:
        return asked == "flown" or asked in known
    f = KIT / f"{house}_in.json"
    if house in LOTS and not f.exists():
        print(f"NOT BUILT YET: {house}, whose deed {deed} is waited for", flush=True)
        return True
    return house in LOTS and deed in {d["name"] for d in json.loads(f.read_text()).get("deeds", [])}


def done_as(asked: str, house: str) -> str:
    """The name under which the page keeps that (asked in src/world/deeds.ts)."""
    return f"{asked[5:]}/been" if asked.startswith("been:") else asked if asked == "flown" or "/" in asked else f"{house}/{asked}"


def answers(name: str, info: dict, t: dict, lot: int, solids: list[dict]) -> tuple[list[dict], list[dict]]:
    """What in a house answers to a visitor (Asset.piece, Asset.deed), in the page's axes; and marks the house's own `solids`, as the kit has them, that go with it."""
    pieces, deeds, known = [], [], {d["name"] for d in info.get("deeds", [])}
    near = asset(name)[0]["near"]
    p, index = near["pos"], near["index"]
    for q in info.get("pieces", []):
        for asked in (q["when"], q.get("until")):
            if asked and not doable(asked, known):
                raise SystemExit(f"{name}: {q['name']} asks for {asked}, which is nothing anybody can do")
        lo, hi = np.minimum(q["lo"], q["hi"]), np.maximum(q["lo"], q["hi"])
        held = ((p >= lo) & (p <= hi)).all(1)[index].sum(1)
        cut = int(((held > 0) & (held < 3)).sum())
        if cut or not (held == 3).any():
            # Loud, but it stops nobody else: the thing simply stays as it was built.
            missing.append(what_ := f"{name}: the box of {q['name']} " + (f"cuts through {cut} triangles" if (held > 0).any() else "is empty") + ", left out")
            print("PIECE LEFT OUT:", what_, flush=True)
            continue
        a, b = page(lo), page(hi)
        pieces.append({"lot": lot, "name": q["name"], "lo": np.round(np.minimum(a, b), 4).tolist(), "hi": np.round(np.maximum(a, b), 4).tolist(), "does": q["does"], "when": q["when"], "takes": q["takes"]}
                      | ({"until": q["until"]} if q.get("until") else {})
                      | ({"hinge": [q["hinge"][0], -q["hinge"][1]], "turn": round(float(np.radians(q["turn"])), 5)} if q["does"] == "swings" else {}))
        if q["does"] == "burns":
            continue
        done = done_as(q["when"], t["lot"])
        for s in [s for s in solids if ((c := np.array(s.get("poly") or [s["at"]])) >= lo[:2] - 0.02).all() and (c <= hi[:2] + 0.02).all() and lo[2] - 0.5 < s.get("z", lo[2]) < hi[2]]:
            s["from" if q["does"] == "comes" else "until"] = done
            if q.get("until"):
                s["until"] = done_as(q["until"], t["lot"])
            if q["does"] == "swings":
                w = np.radians(q["turn"])
                h, m = np.array(q["hinge"]), np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]])
                k = "poly" if "poly" in s else "at"
                solids.append({x: v for x, v in s.items() if x != "until"} | {k: ((np.array(s[k]) - h) @ m + h).tolist(), "from": done})
    for d in info.get("deeds", []):
        if d["after"] and not doable(d["after"], known):
            raise SystemExit(f"{name}: {d['name']} comes after {d['after']}, which is nothing anybody can do")
        x0, y0, x1, y1 = d["box"]
        deeds.append({"lot": lot, "name": d["name"], "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], "on": d["on"], "upper": d["upper"]} | ({"after": d["after"]} if d["after"] else {})
                     | ({"flash": {"at": page(np.array(d["flash"][0], float)).tolist(), "to": page(np.array(d["flash"][1], float)).tolist()} | ({"out": [page(np.array(v, float)).tolist() for v in d["flash"][2:4]]} if len(d["flash"]) > 3 else {})} if d["flash"] else {}))
    return pieces, deeds


def rails() -> dict:
    """The signalman's two runs, in the page's axes before his lot is turned, and where the second leaves the house (src/world/rail.ts)."""
    f = KIT / "engineer_in.json"
    info = json.loads(f.read_text()) if f.exists() else {}
    if "track" not in info or not all((OUT / f"engineer_{k}.crate").exists() for k in ("engine", "tender", "boxcar", "gondola", "caboose")):
        return {}
    track, garden = (np.array(info[k], float) for k in ("track", "garden"))
    steps = np.linalg.norm(np.diff(garden, axis=0), axis=1)
    out = float(steps[: int(np.argmax(garden[:, 1] > 7.62))].sum())
    return {"rails": {"lot": LOTS.index("engineer"), "track": np.round(page(track[::2]), 4).tolist(), "garden": np.round(page(garden[::2]), 4).tolist(), "out": round(out, 3)}}


def world() -> None:
    height = np.load(ROOT / "plan/ground.npy")
    kind = np.load(ROOT / "plan/kind.npy")
    bulbs, power, looks, solids, sounds, lamps, floors, steam, mirrors, spins, eve, pieces, deeds = [], [], [], [], [], [], [], [], [], [], [], [], []
    for t, c, tree in everything():
        if tree and "scale" in t and not (KIT / f"{t['asset']}.npz").exists() and t["where"] == "woods":
            solids.append({"at": [t["x"], t["z"]], "r": round(0.3 * t["scale"], 2), "top": 9})
            continue
        _, info, _ = asset(t["asset"])
        m, at = turn(t["yaw"], t["scale"]), np.array([t["x"], t["y"], t["z"]])
        put = lambda p: page(np.array(p, float)) @ m.T + at  # noqa: B023
        for b in info["bulbs"]:
            bulbs.append(put(b["at"]))
            way = page(np.array(b["dir"], float)) @ (m / t["scale"]).T
            looks.append([*way, KINDS.index(b["kind"]), COLORS.index(b["color"]), c, b["blink"], b["dead"], b["buried"], b["clear"], b["string"]])
            power.append((0, 0, 0) if b["dead"] else strength(b["kind"], b["color"]))
        for lamp in info["lamps"]:
            if lamp["kind"] == "window" or lamp.get("room") == "only light":  # only for tools/light
                continue
            y = 0.2126 * lamp["color"][0] + 0.7152 * lamp["color"][1] + 0.0722 * lamp["color"][2]
            rgb = [v / y * lamp["much"] for v in lamp["color"]]
            if lamp["kind"] == "sodium":
                # The lens one looks into: a bulb like the others, only large. SODIUM: its colour, by which src/world/power.ts knows it.
                bulbs.append(put(lamp["at"]) + [0, 0.12, 0])
                looks.append([0, -1, 0, len(KINDS), 0, c, 0, 0, 0, 0, 0])
                power.append((0, 0, 0))
            lamps.append((put(lamp["at"]), rgb, lamp["kind"] == "sodium", lamp["kind"], c, lamp["size"], lamp.get("room", "")))
        blocks = [dict(s) for s in info["solids"]]
        if info.get("pieces") or info.get("deeds"):
            some, more = answers(info["name"], info, t, LOTS.index(t["lot"]), blocks)
            pieces, deeds = pieces + some, deeds + more
        for s in blocks:
            if "poly" in s:
                solids.append({"poly": [[round(float(v[0]), 3), round(float(v[2]), 3)] for v in (put([*q, 0]) for q in s["poly"])], "top": s.get("top", 9)} | ({"y": round(t["y"] + s["z"], 3)} if "z" in s else {}) | {q: s[q] for q in ("until", "from") if q in s})
            else:
                v = put([*s["at"], 0])
                solids.append({"at": [round(float(v[0]), 3), round(float(v[2]), 3)], "r": round(s["r"] * t["scale"], 3), "top": s.get("top", 9)} | ({"y": round(t["y"] + s["z"], 3)} if "z" in s else {}) | {q: s[q] for q in ("until", "from") if q in s})
        for s in info.get("floors", []):
            v = [put([*q, s["z"]]) for q in s["poly"]]
            floors.append({"poly": [[round(float(q[0]), 3), round(float(q[2]), 3)] for q in v], "y": round(float(v[0][1]), 3), "kind": s["kind"], "circuit": c})
        for *spot, size in [*STEAM.get(info["name"], []), *(q if len(q) == 4 else [*q, 0.09] for q in info.get("steam", []))]:
            v = put(spot)
            steam.append([round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3), size])
        if "spin" in info:
            spins.append([round(float(v), 3) for v in put(info["spin"])] + [c, light_at(info["name"], info["spin"])])
        for name, x_, y_, z_, yaw_, after in info.get("eve", []):
            eve.append({"asset": name, "at": [round(float(v), 4) for v in put([x_, y_, z_])], "yaw": round(t["yaw"] + float(np.radians(yaw_)), 4), "after": after, "circuit": c, "light": light_at(info["name"], [x_, y_, z_])})
        if t["asset"] == "little_spruce":  # beside its foot, on the side one comes from
            x_, z_ = t["x"] + 0.5, t["z"] + 0.95
            i, j = int((x_ + W / 2) / W * height.shape[1]), int((z_ + D / 2) / D * height.shape[0])
            eve.append({"asset": "eve_parcels", "at": [round(x_, 3), round(float(height[j, i]), 3), round(z_, 3)], "yaw": 0.4, "after": 1, "circuit": c, "light": None})
        mirrors += [{"lot": LOTS.index(t["lot"]), **m_} for m_ in info.get("mirrors", [])]
        for s in info["sounds"]:
            v = put(s["at"])
            sounds.append({"kind": s["kind"], "x": round(float(v[0]), 2), "y": round(float(v[1]), 2), "z": round(float(v[2]), 2), "circuit": c})
    bulbs, looks, power = np.array(bulbs, np.float32), np.array(looks, np.float32), np.array(power, np.float32)
    outside = [(at, rgb, s) for at, rgb, s, k, *_ in lamps if s or k in ("porch", "figure", "table")]
    arrays: dict[str, np.ndarray] = {"height": np.round(height * 1000).astype(np.int16), "kind": kind}
    light = LIGHT / "ground.npz"
    baked = dict(np.load(light)) if light.exists() else rough_light(bulbs, power, outside, height)
    if (LIGHT / "air.npz").exists():
        baked |= dict(np.load(LIGHT / "air.npz"))
    if baked["air"].shape[1:3] != (int(D), int(W)):
        raise SystemExit(f"out/light/air.npz is of a tile of {baked['air'].shape[2]} by {baked['air'].shape[1]} m, the plan of {W:.0f} by {D:.0f}: tools/light/air.py first")
    g = baked["ground"].astype(np.float32)
    most = [float(max(np.percentile(g[..., k], 99.95), 1e-3)) for k in range(5)]
    most[:3] = [max(most[:3])] * 3
    most[3] = 1.0
    # What is brighter than the picture can hold loses light and not its colour: red alone cut off would leave green.
    g[..., :3] /= np.maximum(1.0, g[..., :3].max(-1, keepdims=True) / most[0])
    root = np.round(np.sqrt(np.clip(g / np.array(most), 0, 1)) * 255).astype(np.uint8)
    picture(OUT / "ground_a.avif", root[..., :3], 88)
    picture(OUT / "ground_b.avif", np.stack([root[..., 3], root[..., 4], root[..., 4]], -1), 88)
    # Six bits behind the point and not ten: less than a hundredth off, and half the weight once it is squeezed.
    arrays["air"] = ((baked["air"].astype(np.float16).view(np.uint16).astype(np.int32) + 8) & ~15).astype(np.uint16).view(np.float16)
    if "toward" in baked:
        t = baked["toward"].astype(np.float32)
        level = np.stack([t[..., 0] * (1 - t[..., 3]), t[..., 1] * (1 - t[..., 3]), t[..., 4] * (1 - t[..., 7]), t[..., 5] * (1 - t[..., 7])], -1)
        arrays["toward"] = np.round(np.clip(level, -1, 1) * 127).astype(np.int8)
    if "shares" in baked:
        arrays["shares"] = baked["shares"].astype(np.uint8)
    else:
        x, z = np.meshgrid(np.arange(W) + 0.5 - W / 2, np.arange(D) + 0.5 - D / 2)
        d = np.stack([np.hypot(x - lot["x"], z - lot["z"]) for lot in PLAN["lots"]] + [np.hypot(x - 8, z - 8) + 4])
        o = np.argsort(d, 0)
        a, b = (np.take_along_axis(d, o[k : k + 1], 0)[0] for k in (0, 1))
        arrays["shares"] = np.stack([o[0] + 1, o[1] + 1, np.round(255 * b**4 / (a**4 + b**4))], -1).astype(np.uint8)
    if "cover" in baked:
        arrays["cover"] = np.nan_to_num(baked["cover"], nan=0, posinf=0).astype(np.float16)
    arrays["bulb_at"], arrays["bulb_look"] = bulbs, looks
    arrays["lamp"] = np.array([[*at, *rgb, c, size, ["porch", "table", "ceiling", "candle", "fire", "tv", "figure", "sodium"].index(k)] for at, rgb, _, k, c, size, _ in lamps], np.float32)
    rooms = headrooms(height)
    arrays |= {f"room_{i}": far for i, (_, _, far) in enumerate(rooms)}
    kinds = sorted({t["kind"] for t in PLAN["trees"]})
    trees = [[kinds.index(t["kind"]), t["x"], t["y"], t["z"], t["yaw"], t["scale"]] for t in PLAN["trees"]]
    arrays["trees"] = np.array(trees, np.float32)
    head = {"tile": [W, D], "lots": PLAN["lots"], "pond": PLAN["pond"], "road": PLAN["road"], "trails": PLAN.get("trails", []), "cleared": PLAN.get("cleared", []), "prints": PLAN.get("prints", []), "kinds": kinds, "most": [round(v, 5) for v in most], "solids": solids, "pieces": pieces, "deeds": deeds, "hangs": PLAN.get("hangs", []), **rails(), "floors": floors, "rooms": {"cell": headroom.CELL, "most": headroom.MOST, "deep": headroom.IN, "corner": [headroom.X[0], headroom.Y[0]], "of": [[lot, up] for lot, up, _ in rooms]}, "mirrors": mirrors, "spins": spins, "eve": eve, "insides": [[k, LOTS.index(v)] for k, v in INSIDE.items() if (OUT / f"{k}.crate").exists()], "sounds": sounds, "steam": steam,
            "things": [{k: t[k] for k in ("asset", "lot", "x", "y", "z", "yaw") if k in t} for t in PLAN["things"]], "moving": sorted(m for m in MOVING if (OUT / f"{m}.crate").exists()), "yards": sorted(int(f.stem.split("_")[1]) for f in OUT.glob("yard_*.crate")),
            "bulbs": {"kinds": [*KINDS, "sodium"], "size": [*(SIZE[k] for k in KINDS), [0.1, 0.24]], "strength": [*([strength(k, c) for c in COLORS] for k in KINDS), [SODIUM]]},
            "reflects": NUMBER["cat_eye"], "palette": [[s.metres, s.rough, ["matt", "snow", "lit", "screen", "cloth", "leaf"].index(s.kind)] for s in PALETTE.values()], "glow": GLOW}
    crate(OUT / "world.crate", arrays, head)
    print(f"world: {len(bulbs)} bulbs, {len(lamps)} lamps, {len(solids)} solids, {len(trees)} trees, {len(sounds)} sounds; ground light up to {most}")


SIDE = 1024


def textures() -> None:
    """Every material's colour and relief, one picture each, all of a size: the page stacks them."""
    # Which material each file holds: its number may have been another's before.
    note = KIT / "tex/packed.json"
    packed = json.loads(note.read_text()) if note.exists() else {}

    def one(job: tuple[int, str, str]) -> None:
        i, name, kind = job
        source = KIT / f"tex/{name}_{kind}.png"
        if not source.exists():  # announced in the palette, not made yet (tools/kit/textures.py): nobody else has to wait for it
            missing.append(f"picture of {name}")
            source = KIT / f"tex/plastic_{kind}.png"
        out = OUT / f"tex/{i:02d}_{kind}.avif"
        if packed.get(f"{i}{kind}") == name and out.exists() and out.stat().st_mtime > source.stat().st_mtime:
            return
        im = Image.open(source).convert("RGB").resize((SIDE, SIDE), Image.LANCZOS)
        picture(out, np.asarray(im), 80 if kind == "c" else 86)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, [(i, n, k) for i, n in enumerate(PALETTE) for k in "cn"]))
    note.write_text(json.dumps({f"{i}{k}": n for i, n in enumerate(PALETTE) for k in "cn" if (KIT / f"tex/{n}_{k}.png").exists()}))


args = sys.argv[1:]
names = [a for a in args if a not in ("world", "assets", "textures")]
# Always: the page asks for as many as the palette has, and what has not changed costs nothing.
if not args or "textures" in args or "world" in args or names:
    textures()
if not args or "assets" in args or names:
    assets(names)
if not args or "world" in args or names:
    world()
print(f"{sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.1f} MB in {OUT}" + (f"; stand-ins: {', '.join(sorted(set(missing)))}" if missing else ""))
