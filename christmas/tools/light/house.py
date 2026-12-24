# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""The light of one placed house, as pictures over its `light` coordinates. All of it by our own rays: straight from bulbs, lamps and sky without noise, by way of other
surfaces in rounds, each reading the light of the last from the house's own picture.

usage: ~/.cache/vantage-agents/gpu uv run tools/light/house.py NAME [--as ASSET] [--quick] [--cycles]
NAME: a lot of plan.json. --as: another asset stands there instead, and its pictures are called after it. --cycles: what comes by way of other surfaces is baked by Cycles
instead and set beside ours. Needs air.py's ground and air.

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
from air import bounced, texture
from rays import CARD, Tree, direct, from_snow, look, over

from world import (
    KIND,
    KIT,
    LIGHT,
    NAMES,
    ROOT,
    SNOW,
    D,
    Solid,
    W,
    everything,
    land,
    lights,
    mark,
    solid,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel
def sides(id: wp.uint64, pos: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), room: wp.array2d(dtype=float)):
    """How much room there is before a triangle and behind it."""
    f, back = wp.tid()
    p0, p1, p2 = pos[index[f * 3]], pos[index[f * 3 + 1]], pos[index[f * 3 + 2]]
    n = wp.normalize(wp.cross(p1 - p0, p2 - p0))
    if back == 1:
        n = -n
    rng = wp.rand_init(5, f)
    sum = wp.float32(0.0)
    for k in range(24):
        u, v = wp.randf(rng), wp.randf(rng)
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        hit = look(id, p0 + (p1 - p0) * u + (p2 - p0) * v + n * 0.002, over(n, wp.randf(rng), wp.randf(rng)), 3.0)
        sum += wp.where(hit.face < 0, 3.0, hit.t)
    room[f, back] = sum / 24.0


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
           turned: wp.array(dtype=wp.uint8), snow_at: wp.array(dtype=wp.vec3), snow_much: wp.array(dtype=wp.vec3), face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2), first: int, texel: float, many: int, side: int,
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
            dx, dy = (float(k % 2) - 0.5) * 0.5 * texel, (float((k / 2 + k) % 2) - 0.5) * 0.5 * texel
            u = wp.clamp(u + (dx * e1[1] - dy * e1[0]) / det, 0.0, 1.0)
            v = wp.clamp(v + (dy * e0[0] - dx * e0[1]) / det, 0.0, 1.0)
            u, v = u / wp.max(1.0, u + v), v / wp.max(1.0, u + v)
        w = 1.0 - u - v
        p = pos[c0] * u + pos[c1] * v + pos[c2] * w
        n = wp.normalize(nrm[c0] * u + nrm[c1] * v + nrm[c2] * w)
        if turned[f] > wp.uint8(0):
            n = -n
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


@wp.kernel
def round_about(id: wp.uint64, kind: wp.array(dtype=wp.uint8), tone: wp.array(dtype=wp.vec3), own: wp.array(dtype=int), index: wp.array(dtype=int), points: wp.array(dtype=wp.vec3), st: wp.array(dtype=wp.vec3),
                house_index: wp.array(dtype=int), light: wp.array2d(dtype=wp.vec4), more: wp.array2d(dtype=wp.vec2), ground: wp.array2d(dtype=wp.vec4), sky: wp.array2d(dtype=float), air: wp.Texture3D,
                airsky: wp.Texture3D, at: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3), cloth: wp.array(dtype=wp.uint8), side: int, turn: int, a: wp.array(dtype=wp.vec4), b: wp.array(dtype=wp.vec2)):
    """What comes to a texel by way of other surfaces. Where a ray meets the house itself, the light there is read from the house's own picture so far."""
    i = wp.tid()
    rng = wp.rand_init(turn * 6151 + 41, i)
    sum, rest = wp.vec4(), wp.vec2()
    size = light.shape[0]
    for x in range(side):
        for y in range(side):
            n = way[i]
            # Cloth shows what falls on either side of it.
            if cloth[i] > wp.uint8(0) and wp.randf(rng) < 0.55:
                n = -n
            hit = look(id, at[i] + n * 0.006, over(n, (float(x) + wp.randf(rng)) / float(side), (float(y) + wp.randf(rng)) / float(side)), 60.0)
            if hit.face < 0:
                continue
            t = own[hit.face]
            c = tone[hit.face]
            if t >= 0:
                p0, p1, p2 = points[index[hit.face * 3]], points[index[hit.face * 3 + 1]], points[index[hit.face * 3 + 2]]
                e0, e1, e = p1 - p0, p2 - p0, hit.at - p0
                d00, d01, d11, d20, d21 = wp.dot(e0, e0), wp.dot(e0, e1), wp.dot(e1, e1), wp.dot(e, e0), wp.dot(e, e1)
                det = wp.max(d00 * d11 - d01 * d01, 1.0e-16)
                v, w = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
                q = st[house_index[t * 3]] * (1.0 - v - w) + st[house_index[t * 3 + 1]] * v + st[house_index[t * 3 + 2]] * w
                col, row = wp.clamp(int(q[0] * float(size)), 0, size - 1), wp.clamp(int(q[1] * float(size)), 0, size - 1)
                # A lamp glares on what stands right beside it: a few texels that most rays miss and some hit, which shows as blotches. No more counts than a table lamp gives at 20 cm.
                glare, l2 = light[row, col], more[row, col]
                l4 = glare * wp.min(1.0, 2.0 / wp.max(rays.brightest(glare), 1.0e-6))
                # The inside of a wall seen from behind holds the light of its front: it is dark in there.
                if hit.back == 1 and kind[hit.face] != wp.uint8(2):
                    continue
                sum += wp.vec4(l4[0] * c[0], l4[1] * c[1], l4[2] * c[2], l4[3] * (0.8 * c[0] + 0.2 * c[1]))
                rest += wp.vec2(l2[0] * c[1], l2[1] * c[2])
            else:
                u4, s = bounced(id, hit, kind, tone, ground, sky, air, airsky)
                sum += u4
                rest += wp.vec2(0.0, s)
    f = 1.0 / float(side * side)
    a[i] = sum * f
    b[i] = rest * f


def bounces(s: Solid, mesh: wp.Mesh, part: dict, st: wp.array, index: wp.array, outs: list[np.ndarray], outside: list, quick: bool) -> list[np.ndarray]:
    """The light by way of other surfaces on the picture's half size: [electric rgb, (sky, sodium, television)]. Four rounds, each from the light found so far; what later ones would add is guessed from
    how fast they shrink."""
    a, b, where, way = outs
    n = a.shape[0] // 2
    there = where[..., 3] > 0
    pick = there.reshape(n, 2, n, 2).transpose(0, 2, 1, 3).reshape(n, n, 4)
    half, first = pick.any(-1), pick.argmax(-1)
    one = lambda v: np.take_along_axis(v.reshape(n, 2, n, 2, -1).transpose(0, 2, 1, 3, 4).reshape(n, n, 4, -1), first[..., None, None], 2)[:, :, 0]
    mean = lambda v: halve(np.where(there[..., None], v, 0)) / np.maximum(pick.mean(-1), 1e-9)[..., None]
    place, face = one(where)[..., :3], one(way)
    straight = np.concatenate([mean(a), mean(b)], -1)
    arr = lambda v, k: wp.array(v, dtype=k, device=CARD)
    cloth = np.array([k == "cloth" for k in KIND])
    # Which texels are cloth: asked of the picture's triangles once more, on the half size.
    f_, u_ = wp.zeros((n, n), dtype=int, device=CARD), wp.zeros((n, n), dtype=wp.vec2, device=CARD)
    flat = wp.Mesh(points=st, indices=index, bvh_constructor="sah", bvh_leaf_size=2)
    wp.launch(lay, (n, n), [flat.id, n, 1.5 / n], [f_, u_], device=CARD)
    is_cloth = cloth[part["mat"][part["index"][np.maximum(f_.numpy(), 0), 0]]][half]
    fixed = [mesh.id, arr(s.kind, wp.uint8), arr(s.albedo, wp.vec3), arr(s.own, int), mesh.indices, mesh.points, st, index]
    at, to, cl = arr(place[half].astype(np.float32), wp.vec3), arr(face[half].astype(np.float32), wp.vec3), arr(is_cloth.astype(np.uint8), wp.uint8)
    soft, was, step = np.zeros((n, n, 6), np.float32), None, 0.0
    for turn, side in enumerate((3, 3, 3, 4) if quick else (4, 4, 6, 12)):
        total = fill(straight + soft, half).astype(np.float32)
        x, y = wp.zeros(len(at), dtype=wp.vec4, device=CARD), wp.zeros(len(at), dtype=wp.vec2, device=CARD)
        wp.launch(round_about, len(at), [*fixed, arr(total[..., :4], wp.vec4), arr(total[..., 4:], wp.vec2), *outside, at, to, cl, side, turn], [x, y], device=CARD)
        new = np.zeros((n, n, 6), np.float32)
        new[half] = np.c_[x.numpy(), y.numpy()]
        new = np.concatenate([denoise(new[..., :3], half, place, face), denoise(new[..., 3:], half, place, face)], -1)
        grown = new[half].sum(0) - soft[half].sum(0)
        if was is not None:
            step = np.clip(grown / np.maximum(was, 1e-9), 0, 0.7)
        was, last, soft = grown, soft, new
    soft = np.maximum(soft + (soft - last) * step / (1 - step), 0)
    return [soft[..., :3], np.stack([soft[..., 5], soft[..., 3], soft[..., 4]], -1)]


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
    pos, index = land(1)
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


def denoise(a: np.ndarray, there: np.ndarray, place: np.ndarray, way: np.ndarray, reach: float = 0.16) -> np.ndarray:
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
                w = wp.exp(-4.0 * far * far / (reach * reach)) * s / (0.05 + wp.sqrt(wp.length(v[k])))
                sum += v[k] * w
                all += w
                count += 1
                if count > 4000:
                    break
    out[i] = sum / wp.max(all, 1.0e-6)


def bake(folder: Path) -> subprocess.Popen:
    return subprocess.Popen([str(ROOT / "tools/blender-gpu.sh"), "-b", "--factory-startup", "-P", str(ROOT / "tools/light/cycles.py"), "--", str(folder / "job.json")],
                            stdout=(folder / "blender.log").open("w"), stderr=subprocess.STDOUT)


def main() -> None:
    args = sys.argv[1:]
    quick, by_cycles = "--quick" in args, "--cycles" in args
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
    stamp = " ".join(mark(me.parts[k]) for k in ("near", "far"))
    known = folder / "baked.txt"
    if by_cycles and known.exists() and known.read_text() == stamp:
        print("  Cycles has baked this very shape before: taken as it is", flush=True)
    elif by_cycles:
        known.unlink(missing_ok=True)
        (folder / "job.json").write_text(json.dumps(job(placed, lamps, me, asset, quick, folder)))
        for f in folder.glob("*_[01].npy"):
            f.unlink()
        # Blender takes its time to start: it runs while our own rays do.
        blender = bake(folder)
    away = lambda at: np.hypot((at[0] - me.at[0] + W / 2) % W - W / 2, (at[2] - me.at[2] + D / 2) % D - D / 2)
    close = [p for p in placed if away(p.at) < 80]
    outer = [one for one in lamps if one.kind != "tv"]
    # The far shape is only roughly the near one, whose bulbs these are: there a shadow ray stops sooner before its bulb.
    trees = {"near": rays.tree(outer, 0.1, 0.002, 0.02), "far": rays.tree(outer, 0.1, 0.04, 0.02)}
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
    got, soft = {}, {}
    g_, a_ = np.load(LIGHT / "ground.npz"), np.load(LIGHT / "air.npz")
    e = g_["ground"].astype(np.float32)
    outside = [wp.array(e[..., [0, 1, 2, 4]], dtype=wp.vec4, device=CARD), wp.array(e[..., 3], dtype=float, device=CARD), texture(a_["air"]), texture(a_["sky"] / 255.0)]
    cloth = np.array([k == "cloth" for k in KIND])
    for part, size in (("near", 2048), ("far", 1024)):
        s = solid(close, near={asset} if part == "near" else set(), whose=me)
        mesh = rays.mesh(s)
        a = me.parts[part]
        what = np.where(cloth[a["mat"]], 2, np.where(a["mat"] == NAMES.index("snow"), 3, 1)).astype(np.uint8)
        pos = wp.array(me.put(a["pos"]).astype(np.float32), dtype=wp.vec3, device=CARD)
        index = wp.array(a["index"].astype(np.int32).ravel(), dtype=int, device=CARD)
        # Some faces were laid the wrong way round: they look into their own wall, and the side one sees would stay black. They are lit on the other.
        room = wp.zeros((len(a["index"]), 2), dtype=float, device=CARD)
        wp.launch(sides, (len(a["index"]), 2), [mesh.id, pos, index], [room], device=CARD)
        room = room.numpy()
        wrong = (room[:, 0] < 0.12 * room[:, 1]) & (room[:, 1] > 0.4)
        turned = wp.array(wrong.astype(np.uint8), dtype=wp.uint8, device=CARD)
        print(f"  {part}: {wrong.sum()} of {len(wrong)} triangles lie the wrong way round", flush=True)
        nrm = wp.array(me.way(a["nrm"]).astype(np.float32), dtype=wp.vec3, device=CARD)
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
            wp.launch(texels, n, [mesh.id, trees[part], tv, pos, nrm, st, index, kind, turned, snow_at, snow_much, face, bary, first, 1 / size, 1 if quick else 2, 5], bufs, device=CARD)
            for o, b in zip(flats, bufs):
                o[first : first + n] = b.numpy()
        for o, v in zip(outs, flats):
            o[there, : v.shape[1]] = v
        got[part] = outs
        lap(f"straight light, {part}")
        soft[part] = bounces(s, mesh, a, st, index, outs, outside, quick)
        lap(f"bounces, {part}")
        np.savez(folder / f"{part}_own.npz", a=soft[part][0], b=soft[part][1], there=outs[2][..., 3] > 0)
    def finish(cycles: bool) -> None:
        most = {}
        for part, size in (("near", 2048), ("far", 1024)):
            a, b, where, way = got[part]
            there = where[..., 3] > 0
            half = there.reshape(size // 2, 2, size // 2, 2).any((1, 3))
            electric, rest = a[..., :3].copy(), np.stack([b[..., 1], a[..., 3], b[..., 0]], -1)
            if cycles:
                small = halve(np.where(there[..., None], where, 0))
                n_small = halve(np.where(there[..., None], way, 0))
                place = small[..., :3] / np.maximum(small[..., 3:], 1e-9)
                n_small /= np.maximum(np.linalg.norm(n_small, axis=-1, keepdims=True), 1e-9)
                baked = [np.load(folder / f"{part}_{g}.npy") for g in (0, 1)]
                baked[1] = baked[1][..., [2, 0, 1]]
                round_ = [fill(denoise(np.maximum(v, 0), half, place, n_small), half) for v in baked]
                for k, name in enumerate(("electric rgb", "sky, sodium, television")):
                    o, c = soft[part][k][half], round_[k][half]
                    big = c.max(1) > np.median(c.max(1))
                    print(f"  {part}, {name}, bounced: ours over Cycles {(o.sum(0) / np.maximum(c.sum(0), 1e-9)).round(3)}; texel by texel off by {np.median(np.abs(o - c)[big].sum(1) / c[big].sum(1)):.0%} (median, brighter half)", flush=True)
            else:
                round_ = [fill(v, half) for v in soft[part]]
            electric += grow(round_[0], size)
            rest += grow(round_[1], size)
            electric = fill(electric, there)
            rest = fill(halve(np.where(there[..., None], rest, 0)) / np.maximum(there.reshape(size // 2, 2, size // 2, 2).mean((1, 3)), 1e-9)[..., None], half)
            for which, v, on in (("a", electric, there), ("b", rest, half)):
                top = np.maximum(np.percentile(v[on], 99.95, axis=0), 1e-6)
                most[f"{part}_{which}"] = [round(float(x), 7) for x in top]
                png(LIGHT / f"{asset}_{part}_{which}.png", np.round(np.sqrt(np.clip(v / top, 0, 1)) * 65535)[::-1])
            lap(f"finish {part}" + (", by Cycles" if cycles else ""))
        lamp = next((x for x in me.info["lamps"] if x["kind"] == "tv"), None)
        television = (np.array(lamp["color"]) / max(lamp["color"])).round(4).tolist() if lamp else [0.35, 0.55, 1.0]
        used = wp.get_mempool_used_mem_high(CARD)
        (LIGHT / f"{asset}.json").write_text(json.dumps({"most": most, "hash": {k: mark(me.parts[k]) for k in ("near", "far")}, "television": television, "sodium": [1, 0.26, 0], "seconds": clock, "card_MB": round(used / 1e6), "cycles": cycles, "quick": quick}, indent=1))
        print(f"{asset}: {time.time() - t0:.0f} s, {used / 1e6:.0f} MB on the card besides Blender; most {most}", flush=True)

    finish(False)
    if blender:
        if blender.wait():
            # On a machine shared with others it may be shot by mistake: once more, then give up.
            print((folder / "blender.log").read_text()[-400:], flush=True)
            blender = bake(folder)
        if blender.wait():
            raise SystemExit(f"Blender failed: {folder / 'blender.log'}")
        known.write_text(stamp)
        lap("waiting for Cycles")
    if by_cycles:
        finish(True)
        print((folder / "blender.log").read_text()[-600:])


if __name__ == "__main__":
    main()
