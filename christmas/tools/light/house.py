# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""The light of one placed house, as pictures over its `light` coordinates.

usage: ~/.cache/vantage-agents/cpu uv run tools/light/house.py NAME [--as ASSET] [--quick] [--straight]
NAME: a lot of plan.json. --as: another asset stands there instead, and its pictures are called after it. --straight: without Cycles, straight light and sky only.

What comes straight from bulbs, lamps and sky is worked out by our own rays, exactly and without noise; what comes by way of other surfaces Cycles bakes at half the size.
out/light/NAME_near_a.png 2048, NAME_far_a.png 1024   16 bits, rgb: electric light, its own circuit's and everyone else's, without televisions
out/light/NAME_near_b.png 1024, NAME_far_b.png 512    16 bits: red sky (1 is all of it), green sodium, blue television
out/light/NAME.json   {"most": {"near_a": [r, g, b], "near_b": ..., ...}, "television": [r, g, b], ...}: value = most * (texel / 65535) ** 2, in the units of world.py.
The first row of a picture is the top one, v = 1, as Blender saves them. `hash` is the shape each was worked out for, as in things.json. Curtains hold what they show from either side: 0.45 of the light before them and 0.55 of that behind.
Snow over buried bulbs holds its glow in the electric light.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import warp as wp
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rays
from rays import CARD, Tree, direct, from_snow, over

from world import (
    KIND,
    KIT,
    LIGHT,
    NAMES,
    ROOT,
    SNOW,
    D,
    W,
    everything,
    land,
    lights,
    solid,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel
def lay(flat: wp.uint64, size: int, reach: float, face: wp.array2d(dtype=int), uv: wp.array2d(dtype=wp.vec2)):
    """Which triangle each texel lies on, or next to."""
    j, i = wp.tid()
    q = wp.mesh_query_point_no_sign(flat, wp.vec3((float(i) + 0.5) / float(size), (float(j) + 0.5) / float(size), 0.0), reach)
    face[j, i] = -1
    if q.result:
        face[j, i] = q.face
        uv[j, i] = wp.vec2(q.u, q.v)


@wp.kernel
def texels(id: wp.uint64, t: Tree, tv: Tree, pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), st: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), kind: wp.array(dtype=wp.uint8),
           snow_at: wp.array(dtype=wp.vec3), snow_much: wp.array(dtype=wp.vec3), face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2), first: int, texel: float, many: int, side: int,
           a: wp.array(dtype=wp.vec4), b: wp.array(dtype=wp.vec2), where: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3)):
    """a: electric rgb and sodium; b: television and how much of the sky is open; where: the place; way: which way it faces."""
    i = wp.tid()
    rng = wp.rand_init(17, first + i)
    f = face[first + i]
    c0, c1, c2 = index[f * 3], index[f * 3 + 1], index[f * 3 + 2]
    # How the weights of the corners change across the picture.
    e0, e1 = st[c0] - st[c2], st[c1] - st[c2]
    det = e0[0] * e1[1] - e1[0] * e0[1]
    g = wp.normalize(wp.cross(pos[c1] - pos[c0], pos[c2] - pos[c0]))
    what = kind[c0]
    got, more = wp.vec4(), wp.vec2()
    faint = wp.float32(0.0)
    for k in range(many):
        u, v = uv[first + i][0], uv[first + i][1]
        if many > 1 and wp.abs(det) > 1.0e-14:
            dx, dy = (float(k % 2) - 0.5) * 0.5 * texel, (float((k / 2) % 2) - 0.5) * 0.5 * texel
            u = wp.clamp(u + (dx * e1[1] - dy * e1[0]) / det, 0.0, 1.0)
            v = wp.clamp(v + (dy * e0[0] - dx * e0[1]) / det, 0.0, 1.0)
            u, v = u / wp.max(1.0, u + v), v / wp.max(1.0, u + v)
        w = 1.0 - u - v
        p = pos[c0] * u + pos[c1] * v + pos[c2] * w
        n = wp.normalize(nrm[c0] * u + nrm[c1] * v + nrm[c2] * w)
        o = g
        if wp.dot(g, n) < 0.0:
            o = -g
        seed = wp.rand_init(int(rng) + 77 * k, i)
        start = p + o * 0.004
        if k == 0:
            faint = rays.least(t, start, n, 1.0, 0.0001)
        light = rays.straight(id, t, start, n, 1.0, 0.0001, 0.004, faint, seed).light
        screen = direct(id, tv, start, n, 1.0, 0.0001, 0.004, seed).light[0]
        if what == wp.uint8(2):
            light = light * 0.45 + 0.55 * direct(id, t, p - o * 0.004, -n, 1.0, 0.0001, 0.004, seed).light
            screen = screen * 0.45 + 0.55 * direct(id, tv, p - o * 0.004, -n, 1.0, 0.0001, 0.004, seed).light[0]
        if what == wp.uint8(3) and snow_at.shape[0] > 0:
            glow = from_snow(p, n, snow_at, snow_much, 0.0)
            light += wp.vec4(glow[0], glow[1], glow[2], 0.0)
        got += light
        more += wp.vec2(screen, 0.0)
        if k == 0:
            where[i] = p
            way[i] = n
            free = wp.float32(0.0)
            for x in range(side):
                for y in range(side):
                    d = over(n, (float(x) + wp.randf(rng)) / float(side), (float(y) + wp.randf(rng)) / float(side))
                    if wp.dot(d, o) > 0.0 and not rays.blocked(id, start, d, 60.0):
                        free += 1.0
            more += wp.vec2(0.0, float(many) * free / float(side * side))
    a[i] = got / float(many)
    b[i] = more / float(many)


def png(path: Path, a: np.ndarray) -> None:
    """RGB of 16 bits, which PIL cannot write."""
    h, w, _ = a.shape
    raw = np.frombuffer(a.astype(">u2").tobytes(), np.uint8).reshape(h, w * 6)
    up = raw.copy()
    up[1:] -= raw[:-1]
    body = np.concatenate([np.full((h, 1), 2, np.uint8), up], 1).tobytes()
    chunk = lambda tag, d: struct.pack(">I", len(d)) + tag + d + struct.pack(">I", zlib.crc32(tag + d))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(body, 3)) + chunk(b"IEND", b""))


def fill(a: np.ndarray, there: np.ndarray) -> np.ndarray:
    """Texels nothing lies on take the nearest one's light, and far from any the mean of what lies about, so that no mipmap mixes in black."""
    away, at = ndimage.distance_transform_edt(~there, return_indices=True)
    a, there = a[tuple(at)], away < 8
    levels = [(np.where(there[..., None], a, 0), there.astype(np.float32))]
    while levels[-1][0].shape[0] > 1:
        v, w = levels[-1]
        n = v.shape[0] // 2
        s = w.reshape(n, 2, n, 2).sum((1, 3))
        levels.append(((v * w[..., None]).reshape(n, 2, n, 2, -1).sum((1, 3)) / np.maximum(s, 1e-9)[..., None], np.minimum(s, 1)))
    out = levels[-1][0]
    for v, w in reversed(levels[:-1]):
        out = np.where(w[..., None] > 0, v, out.repeat(2, 0).repeat(2, 1))
    return out


def grow(a: np.ndarray, size: int) -> np.ndarray:
    """A picture twice as large, smoothly."""
    while a.shape[0] < size:
        p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
        q = 0.75 * p[1:-1] + 0.25 * p[:-2], 0.75 * p[1:-1] + 0.25 * p[2:]
        v = np.stack(q, 1).reshape(-1, *p.shape[1:])
        q = 0.75 * v[:, 1:-1] + 0.25 * v[:, :-2], 0.75 * v[:, 1:-1] + 0.25 * v[:, 2:]
        a = np.stack(q, 2).reshape(v.shape[0], -1, a.shape[-1])
    return a


def halve(a: np.ndarray) -> np.ndarray:
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2, -1).mean((1, 3))


def job(placed: list, lamps: list, me, asset: str, quick: bool, folder: Path) -> dict:
    """What Cycles needs to see: the house, what stands within reach of it, the ground there and the lights that matter."""
    away = lambda at: np.hypot((at[0] - me.at[0] + W / 2) % W - W / 2, (at[2] - me.at[2] + D / 2) % D - D / 2)
    things = []
    for p in placed:
        if p is me or p.stand_in or away(p.at) > (24 if p.tree else 34):
            continue
        s = float(np.linalg.norm(p.turn[:, 0]))
        things.append({"asset": p.asset, "part": "far", "x": p.at[0], "y": p.at[1], "z": p.at[2], "yaw": float(np.arctan2(p.turn[0, 2], p.turn[0, 0])), "scale": s})
    yaw = float(np.arctan2(me.turn[0, 2], me.turn[0, 0]))
    for part in ("near", "far"):
        things.append({"asset": asset, "part": part, "x": me.at[0], "y": me.at[1], "z": me.at[2], "yaw": yaw, "scale": 1.0, "bake": part})
    pos, index = land(2, 0.0)
    q = pos[index[:, 0]]
    index = index[np.maximum(np.abs(q[:, 0] - me.at[0]), np.abs(q[:, 2] - me.at[2])) < 34]
    used, back = np.unique(index, return_inverse=True)
    np.savez(folder / "ground.npz", pos=pos[used], index=back.reshape(-1, 3))
    rows = []
    for one in lamps:
        far = away(one.at)
        if one.kind == "sodium" and far < 70:
            rows.append([*one.at, one.rgb.max(), 0, 0, one.size, 1.5])
        elif one.kind == "tv" and one.circuit == me.circuit:
            rows.append([*one.at, 0, one.rgb.max(), 0, one.size, 1])
        elif one.kind not in ("sodium", "tv") and far < 26:
            rows.append([*one.at, *(one.rgb * (1 - 0.5 * one.buried)), max(one.size, 0.012), 0])
    np.save(folder / "lights.npy", np.array(rows, np.float64).reshape(-1, 8))
    n = 32 if quick else 96
    return {"ground": str(folder / "ground.npz"), "things": things, "lights": str(folder / "lights.npy"),
            "bake": [{"object": part, "group": g, "size": size, "samples": n, "out": str(folder / f"{part}_{g}.npy")} for part, size in (("near", 1024), ("far", 512)) for g in (0, 1)]}


def denoise(a: np.ndarray, there: np.ndarray, place: np.ndarray, way: np.ndarray, reach: float = 0.12) -> np.ndarray:
    """Evens out bounced light among texels that lie near one another on the same side of things, wherever they lie in the picture: no seams where the surface was cut open."""
    pts, nrm = place[there].astype(np.float32), way[there].astype(np.float32)
    v = a[there].astype(np.float32)
    # Rare bright specks first: nothing may stand far above what its surroundings make of it.
    grid = wp.HashGrid(128, 128, 128, device=CARD)
    P, N = wp.array(pts, dtype=wp.vec3, device=CARD), wp.array(nrm, dtype=wp.vec3, device=CARD)
    grid.build(P, reach)
    root = wp.array(v, dtype=wp.vec3, device=CARD)
    for step in range(2):
        out = wp.zeros(len(v), dtype=wp.vec3, device=CARD)
        wp.launch(even, len(v), [grid.id, P, N, root, reach * (1 if step else 0.7), step], [out], device=CARD)
        root = out
    r = np.zeros_like(a)
    r[there] = root.numpy()
    return r


@wp.kernel
def even(grid: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), reach: float, step: int, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    sum, all = wp.vec3(), wp.float32(0.0)
    q = wp.hash_grid_query(grid, p[i], reach)
    k = wp.int32(0)
    count = wp.int32(0)
    while wp.hash_grid_query_next(q, k):
        d = p[k] - p[i]
        far = wp.length(d)
        if far < reach:
            s = wp.dot(n[k], n[i])
            flat = wp.abs(wp.dot(d, n[i])) / (0.02 + far)
            if s > 0.7 and flat < 0.5:
                # Weighed by a root, so that one wild ray does not smear over all its neighbours.
                w = wp.exp(-4.0 * far * far / (reach * reach)) * s / (0.02 + wp.sqrt(wp.length(v[k])))
                sum += v[k] * w
                all += w
                count += 1
                if count > 400:
                    break
    out[i] = sum / wp.max(all, 1.0e-6)


def bake(folder: Path) -> subprocess.Popen:
    return subprocess.Popen([str(ROOT / "tools/blender-gpu.sh"), "-b", "--factory-startup", "-P", str(ROOT / "tools/light/cycles.py"), "--", str(folder / "job.json")],
                            stdout=(folder / "blender.log").open("w"), stderr=subprocess.STDOUT)


def main() -> None:
    args = sys.argv[1:]
    quick, straight_only = "--quick" in args, "--straight" in args
    lot = args[0]
    asset = args[args.index("--as") + 1] if "--as" in args else lot
    if not (KIT / f"{asset}.npz").exists():
        raise SystemExit(f"{asset} is not built yet: no out/kit/{asset}.npz")
    t0, clock = time.time(), {}

    def lap(name: str) -> None:
        clock[name] = round(time.time() - t0 - sum(clock.values()), 1)
        print(f"  {name}: {clock[name]} s", flush=True)

    placed = everything(swap={lot: asset} if asset != lot else None)
    me = next(p for p in placed if p.asset == asset and p.thing < 0 and not p.tree)
    lamps = lights(placed)
    folder = LIGHT / "work" / asset
    folder.mkdir(parents=True, exist_ok=True)
    blender = None
    if not straight_only:
        (folder / "job.json").write_text(json.dumps(job(placed, lamps, me, asset, quick, folder)))
        for f in folder.glob("*_[01].npy"):
            f.unlink()
        # Blender takes its time to start: it runs while our own rays do.
        blender = bake(folder)
    away = lambda at: np.hypot((at[0] - me.at[0] + W / 2) % W - W / 2, (at[2] - me.at[2] + D / 2) % D - D / 2)
    close = [p for p in placed if away(p.at) < 80]
    tree = rays.tree([one for one in lamps if one.kind != "tv"], 0.1, 0.02, 0.02)
    tvs = [one for one in lamps if one.kind == "tv" and one.circuit == me.circuit]
    if not tvs:
        tvs = [type(lamps[0])(me.at + (0, 1, 0), np.array([1e-9] * 3), 0.1, me.circuit, "tv")]
    for one in tvs:
        one.rgb = np.array([one.rgb.max(), 0, 0])
    tv = rays.tree(tvs, 0.06, 0.05)
    own = [one for one in lamps if one.buried > 0 and away(one.at) < 20]
    snow_at = wp.array(np.array([one.at for one in own], np.float32).reshape(-1, 3), dtype=wp.vec3, device=CARD)
    snow_much = wp.array(np.array([one.rgb * one.buried / SNOW for one in own], np.float32).reshape(-1, 3), dtype=wp.vec3, device=CARD)
    lap("gather")
    got = {}
    cloth = np.array([k == "cloth" for k in KIND])
    for part, size in (("near", 2048), ("far", 1024)):
        s = solid(close, near={asset} if part == "near" else set())
        mesh = rays.mesh(s)
        a = me.parts[part]
        what = np.where(cloth[a["mat"]], 2, np.where(a["mat"] == NAMES.index("snow"), 3, 1)).astype(np.uint8)
        pos = wp.array(me.put(a["pos"]).astype(np.float32), dtype=wp.vec3, device=CARD)
        nrm = wp.array(me.way(a["nrm"]).astype(np.float32), dtype=wp.vec3, device=CARD)
        index = wp.array(a["index"].astype(np.int32).ravel(), dtype=int, device=CARD)
        uv = np.c_[a["light"], np.zeros(len(a["light"]))].astype(np.float32)
        st = wp.array(uv, dtype=wp.vec3, device=CARD)
        flat = wp.Mesh(points=st, indices=index, bvh_constructor="sah", bvh_leaf_size=2)
        kind = wp.array(what, dtype=wp.uint8, device=CARD)
        face, bary = wp.zeros((size, size), dtype=int, device=CARD), wp.zeros((size, size), dtype=wp.vec2, device=CARD)
        wp.launch(lay, (size, size), [flat.id, size, 1.5 / size], [face, bary], device=CARD)
        faces = face.numpy()
        there = faces >= 0
        face, bary = wp.array(faces[there], dtype=int, device=CARD), wp.array(bary.numpy()[there], dtype=wp.vec2, device=CARD)
        lap(f"lay out, {part}, {there.sum() / 1e6:.2f} M texels")
        outs = [np.zeros((size, size, n), np.float32) for n in (4, 2, 4, 3)]
        outs[2][there, 3] = 1
        flats = [np.zeros((there.sum(), n), np.float32) for n in (4, 2, 3, 3)]
        step = 1 << 18
        for first in range(0, len(flats[0]), step):
            n = min(step, len(flats[0]) - first)
            bufs = [wp.zeros(n, dtype=k, device=CARD) for k in (wp.vec4, wp.vec2, wp.vec3, wp.vec3)]
            wp.launch(texels, n, [mesh.id, tree, tv, pos, nrm, st, index, kind, snow_at, snow_much, face, bary, first, 1 / size, 1 if quick else 4, 5], bufs, device=CARD)
            for o, b in zip(flats, bufs):
                o[first : first + n] = b.numpy()
        for o, v in zip(outs, flats):
            o[there, : v.shape[1]] = v
        got[part] = outs
        lap(f"straight light, {part}")
    def finish(bounced: bool) -> None:
        most = {}
        for part, size in (("near", 2048), ("far", 1024)):
            a, b, where, way = got[part]
            there = where[..., 3] > 0
            half = there.reshape(size // 2, 2, size // 2, 2).any((1, 3))
            electric, rest = a[..., :3].copy(), np.stack([b[..., 1], a[..., 3], b[..., 0]], -1)
            if bounced:
                small = halve(np.where(there[..., None], where, 0))
                n_small = halve(np.where(there[..., None], way, 0))
                place = small[..., :3] / np.maximum(small[..., 3:], 1e-9)
                n_small /= np.maximum(np.linalg.norm(n_small, axis=-1, keepdims=True), 1e-9)
                soft = [np.load(folder / f"{part}_{g}.npy") for g in (0, 1)]
                soft[1] = soft[1][..., [2, 0, 1]]
                soft = [fill(denoise(np.maximum(v, 0), half, place, n_small), half) for v in soft]
                electric += grow(soft[0], size)
                rest += grow(soft[1], size)
            electric = fill(electric, there)
            rest = fill(halve(np.where(there[..., None], rest, 0)) / np.maximum(there.reshape(size // 2, 2, size // 2, 2).mean((1, 3)), 1e-9)[..., None], half)
            for which, v, on in (("a", electric, there), ("b", rest, half)):
                top = np.maximum(np.percentile(v[on], 99.95, axis=0), 1e-6)
                most[f"{part}_{which}"] = [round(float(x), 7) for x in top]
                png(LIGHT / f"{asset}_{part}_{which}.png", np.round(np.sqrt(np.clip(v / top, 0, 1)) * 65535)[::-1])
            lap(f"finish {part}" + ("" if bounced else ", straight only"))
        lamp = next((x for x in me.info["lamps"] if x["kind"] == "tv"), None)
        television = (np.array(lamp["color"]) / max(lamp["color"])).round(4).tolist() if lamp else [0.35, 0.55, 1.0]
        used = wp.get_mempool_used_mem_high(CARD)
        (LIGHT / f"{asset}.json").write_text(json.dumps({"most": most, "hash": {k: mark(me.parts[k]) for k in ("near", "far")}, "television": television, "sodium": [1, 0.26, 0], "seconds": clock, "card_MB": round(used / 1e6), "bounced": bounced, "quick": quick}, indent=1))
        print(f"{asset}: {time.time() - t0:.0f} s, {used / 1e6:.0f} MB on the card besides Blender; most {most}", flush=True)

    # Other agents' Blenders may be ahead of ours for minutes: until then the house is lit by its lamps alone.
    if not blender or "stage:" not in (folder / "blender.log").read_text():
        finish(False)
    if blender:
        if blender.wait():
            # On a machine shared with others it may be shot by mistake: once more, then give up.
            print((folder / "blender.log").read_text()[-400:], flush=True)
            blender = bake(folder)
        if blender.wait():
            raise SystemExit(f"Blender failed: {folder / 'blender.log'}")
        lap("waiting for Cycles")
        finish(True)
        print((folder / "blender.log").read_text()[-600:])


if __name__ == "__main__":
    main()
