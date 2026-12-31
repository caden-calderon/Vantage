# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""The light of one placed house, as pictures over its `light` coordinates. All of it by our own rays: straight from bulbs, lamps and sky without noise, by way of other
surfaces in rounds, each reading the light of the last from the house's own picture.

usage: ~/.cache/vantage-agents/gpu uv run tools/light/house.py NAME ... [--as ASSET] [--quick] [--cycles]
NAME: lots of plan.json, all in one go. --as: another asset stands on the first instead, and its pictures are called after it. --cycles: what comes by way of other surfaces is baked by Cycles
instead and set beside ours. Needs air.py's ground and air.

out/light/NAME_near_a.png 2048 (4096 for the inside of a house one can walk into), NAME_far_a.png 1024   16 bits, rgb: electric light, its own circuit's and everyone else's, without televisions
out/light/NAME_near_b.png 1024, NAME_far_b.png 512    16 bits: red sky (1 is all of it), green sodium and whatever burns with a flame, blue television
out/light/NAME.json   {"most": {"near_a": [r, g, b], "near_b": ..., ...}, "television": [r, g, b], ...}: value = most * (texel / 65535) ** 2, in the units of world.py.
The first row of a picture is the top one, v = 1, as Blender saves them. `hash` is the shape each was worked out for, as in things.json. Curtains hold what they show from either side: 0.45 of the light before them and 0.55 of that behind.
Snow over buried bulbs holds its glow in the electric light.
Fires and candles are on no circuit and must be told from what is: their light lies with the street lamps', which hardly reach into a room, and the page knows by the place which of the two it is
(src/world/flames.ts has the rooms). `flames` in the JSON says that it was done so.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import warp as wp
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rays
from air import bounced, texture
from rays import CARD, Tree, direct, from_snow, look, over, together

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
    heights,
    indoors,
    land,
    lights,
    mark,
    solid,
)
from world import glow as pale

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
def looks_out(id: wp.uint64, pos: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), open: wp.array(dtype=float)):
    """How much of what lies before a triangle is a metre off or more. Of a worktop that is all but covered by a cloth, on a hollow cupboard, `sides` alone thinks that it was laid the wrong way round, and it got the cupboard's dark."""
    f = wp.tid()
    p0, p1, p2 = pos[index[f * 3]], pos[index[f * 3 + 1]], pos[index[f * 3 + 2]]
    n = wp.normalize(wp.cross(p1 - p0, p2 - p0))
    rng = wp.rand_init(6, f)
    many = wp.float32(0.0)
    for k in range(240):
        u, v = wp.randf(rng), wp.randf(rng)
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        hit = look(id, p0 + (p1 - p0) * u + (p2 - p0) * v + n * 0.002, over(n, wp.randf(rng), wp.randf(rng)), 1.0)
        many += wp.where(hit.face < 0, 1.0, 0.0)
    open[f] = many / 240.0


@wp.kernel
def in_sight(id: wp.uint64, pos: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), kind: wp.array(dtype=wp.uint8), turned: wp.array(dtype=wp.uint8), eyes: wp.array(dtype=wp.vec3), many: int,
             seen: wp.array(dtype=wp.uint8)):
    """Whether a triangle can be seen from any place where a walker may stand."""
    f = wp.tid()
    p0, p1, p2 = pos[index[f * 3]], pos[index[f * 3 + 1]], pos[index[f * 3 + 2]]
    n = wp.normalize(wp.cross(p1 - p0, p2 - p0))
    if turned[f] > wp.uint8(0):
        n = -n
    rng = wp.rand_init(77, f)
    # Of a worktop under a cloth a corner may look out, before a few of all the places in the house: with too few tries it counts as hidden, and gets the blocks of dark that hidden things do with.
    tries = many
    if wp.length(wp.cross(p1 - p0, p2 - p0)) > 0.0002:
        tries = many * 10
    for k in range(tries):
        u, v = wp.randf(rng), wp.randf(rng)
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        p = p0 + (p1 - p0) * u + (p2 - p0) * v
        to = eyes[wp.randi(rng, 0, eyes.shape[0])] - p
        side = wp.dot(to, n)
        o = n * 0.004
        if side < 0.0:
            if kind[index[f * 3]] != wp.uint8(2):
                continue
            o = -o
        far = wp.length(to)
        if not rays.blocked(id, p + o, to / far, far):
            seen[f] = wp.uint8(1)
            break


@wp.kernel
def places(pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), turned: wp.array(dtype=wp.uint8), face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2),
           where: wp.array(dtype=wp.vec3), way: wp.array(dtype=wp.vec3)):
    """Where each texel lies and which way it faces."""
    i = wp.tid()
    f = face[i]
    c0, c1, c2 = index[f * 3], index[f * 3 + 1], index[f * 3 + 2]
    u, v = uv[i][0], uv[i][1]
    where[i] = pos[c0] * u + pos[c1] * v + pos[c2] * (1.0 - u - v)
    n = wp.normalize(nrm[c0] * u + nrm[c1] * v + nrm[c2] * (1.0 - u - v))
    if turned[f] > wp.uint8(0):
        n = -n
    way[i] = n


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
def texels(id: wp.uint64, t: Tree, tv: Tree, fire: Tree, pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), st: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), kind: wp.array(dtype=wp.uint8),
           turned: wp.array(dtype=wp.uint8), snow_at: wp.array(dtype=wp.vec3), snow_much: wp.array(dtype=wp.vec3), face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2), first: int, texel: float, many: int, side: int,
           a: wp.array(dtype=wp.vec4), b: wp.array(dtype=wp.vec2)):
    """a: electric rgb and sodium; b: television and how much of the sky is open."""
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
        burnt = direct(id, fire, start, n, 1.0, 0.0001, 0.004, seed).light[0]
        if what == wp.uint8(2):
            light = light * 0.45 + 0.55 * direct(id, t, p - o * 0.004, -n, 1.0, 0.0001, 0.004, seed).light
            screen = screen * 0.45 + 0.55 * direct(id, tv, p - o * 0.004, -n, 1.0, 0.0001, 0.004, seed).light[0]
            burnt = burnt * 0.45 + 0.55 * direct(id, fire, p - o * 0.004, -n, 1.0, 0.0001, 0.004, seed).light[0]
        if what == wp.uint8(3) and snow_at.shape[0] > 0:
            glow = from_snow(p, n, snow_at, snow_much, 0.0)
            light += wp.vec4(glow[0], glow[1], glow[2], 0.0)
        got += light + wp.vec4(0.0, 0.0, 0.0, burnt)
        more += wp.vec2(screen, 0.0)
        if k == 0:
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


def sizes(me) -> tuple[tuple[str, int], tuple[str, int]]:
    """Texels along a side of each picture. One stands within an arm's length of everything in a house one can walk into, so its inside gets four times as many."""
    return (("near", 4096 if me.asset.endswith("_in") else 2048), ("far", 1024))


def blocks(v: np.ndarray, k: int) -> np.ndarray:
    """A picture's texels gathered in squares of k: (rows, columns, k * k, ...)."""
    n = v.shape[0] // k
    return v.reshape(n, k, n, k, -1).transpose(0, 2, 1, 3, 4).reshape(n, n, k * k, -1)


def bounces(s: Solid, mesh: wp.Mesh, st: wp.array, index: wp.array, a: np.ndarray, b: np.ndarray, where: np.ndarray, way: np.ndarray, there: np.ndarray, seen: np.ndarray, is_cloth: np.ndarray,
            outside: list, quick: bool) -> list[np.ndarray]:
    """The light by way of other surfaces on the picture's half size: [electric rgb, (sky, sodium, television)]. Three rounds over everything at a quarter of the size, each from the light found so
    far; what later ones would add is guessed from how fast they shrink. From that sum one careful round for what can be seen."""
    arr = lambda v, k: wp.array(v, dtype=k, device=CARD)
    fixed = [mesh.id, arr(s.kind, wp.uint8), arr(s.albedo, wp.vec3), arr(s.own, int), mesh.indices, mesh.points, st, index]

    def picked(on: np.ndarray, k: int) -> tuple:
        """The first texel that counts in each square of k."""
        c = blocks(on, k)[..., 0]
        have, first = c.any(-1), c.argmax(-1)[..., None, None]
        return have, *(np.take_along_axis(blocks(v, k), first, 2)[:, :, 0] for v in (where, way, is_cloth))

    def gather(total: np.ndarray, spots: tuple, side: int, turn: int, reach: float) -> np.ndarray:
        have, at, to, cl = spots
        order = together(at[have], to[have])
        x, y = wp.zeros(int(have.sum()), dtype=wp.vec4, device=CARD), wp.zeros(int(have.sum()), dtype=wp.vec2, device=CARD)
        wp.launch(round_about, len(x), [*fixed, arr(total[..., :4], wp.vec4), arr(total[..., 4:], wp.vec2), *outside, arr(at[have][order], wp.vec3), arr(to[have][order], wp.vec3), arr(cl[have][order, 0].astype(np.uint8), wp.uint8),
                                        side, turn], [x, y], device=CARD)
        new = np.zeros((*have.shape, 6), np.float32)
        back = np.empty((len(x), 6), np.float32)
        back[order] = np.c_[x.numpy(), y.numpy()]
        new[have] = back
        return np.concatenate([denoise(new[..., k : k + 3], have, at, to, reach) for k in (0, 3)], -1)

    weight = np.maximum(blocks(there, 4)[..., 0].sum(-1), 1)[..., None]
    straight = np.concatenate([(blocks(v, 4) * blocks(there, 4)).sum(2) / weight for v in (a, b)], -1).astype(np.float32)
    rough = picked(there, 4)
    soft, was, step = np.zeros_like(straight), None, 0.0
    for turn, side in enumerate((3, 3, 3) if quick else (4, 4, 6)):
        new = gather(fill(straight + soft, rough[0]).astype(np.float32), rough, side, turn, 0.25)
        grown = new[rough[0]].sum(0) - soft[rough[0]].sum(0)
        if was is not None:
            step = np.clip(grown / np.maximum(was, 1e-9), 0, 0.7)
        was, last, soft = grown, soft, new
    soft = np.maximum(soft + (soft - last) * step / (1 - step), 0)
    fine = picked(seen, 2)
    full = grow(fill(soft, rough[0]), a.shape[0] // 2).astype(np.float32)
    inside = a.shape[0] > 2048
    full[fine[0]] = gather(fill(straight + soft, rough[0]).astype(np.float32), fine, 5 if quick else 15 if inside else 10, 7, 0.2 if inside else 0.16)[fine[0]]
    return [full[..., :3], np.stack([full[..., 5], full[..., 3], full[..., 4]], -1)]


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
                w = wp.exp(-4.0 * far * far / (reach * reach)) * s / (0.4 + wp.sqrt(wp.length(v[k])))
                sum += v[k] * w
                all += w
                count += 1
                if count > 4000:
                    break
    out[i] = sum / wp.max(all, 1.0e-6)


def bake(folder: Path) -> subprocess.Popen:
    return subprocess.Popen([str(ROOT / "tools/blender-gpu.sh"), "-b", "--factory-startup", "-P", str(ROOT / "tools/light/cycles.py"), "--", str(folder / "job.json")],
                            stdout=(folder / "blender.log").open("w"), stderr=subprocess.STDOUT)


FLAMES = "fire", "candle"


class Street:
    """What all houses share: everything placed, its lights, the light outside."""

    def __init__(self, swap: dict[str, str]) -> None:
        self.placed = everything(swap=swap)
        # What a drawn window sends out is meant for the snow: its own wall never sees it.
        self.lamps = [one for one in lights(self.placed, indoors=True) if one.kind != "window"]
        g, a = np.load(LIGHT / "ground.npz"), np.load(LIGHT / "air.npz")
        e = g["ground"].astype(np.float32)
        self.outside = [wp.array(e[..., [0, 1, 2, 4]], dtype=wp.vec4, device=CARD), wp.array(e[..., 3], dtype=float, device=CARD), texture(a["air"]), texture(a["sky"] / 255.0)]
        outer = [one for one in self.lamps if one.kind not in ("tv", *FLAMES)]
        # The far shape is only roughly the near one, whose bulbs these are: there a shadow ray stops sooner before its bulb.
        self.trees = {"near": rays.tree(outer, 0.1, 0.002, 0.02), "far": rays.tree(outer, 0.1, 0.04, 0.02)}
        # Indoors the lamps next door would count as what could be here, were it not for the wall, and the one lamp there is as faint, to be drawn by lot: every dim wall came out in specks.
        # Without FINAL=1 in the environment that is put up with: it takes a third of the time.
        self.trees["inside"] = rays.tree(outer, 0.05 if os.environ.get("FINAL") else 0.1, 0.002, 0.0004 if os.environ.get("FINAL") else 0.002)
        self.walls, self.ground = indoors(self.placed, 4), heights()

    def eyes(self, me, many: int = 6000) -> np.ndarray:
        """Where a walker's eyes can be round a house: half of them right by its walls, on its steps too, the others up to 35 m away."""
        rng = np.random.default_rng(4)
        nz, nx = self.walls.shape
        i, j = int((me.at[0] + W / 2) * 4), int((me.at[2] + D / 2) * 4)
        z, x = np.mgrid[max(0, j - 140) : min(nz, j + 140), max(0, i - 140) : min(nx, i + 140)]
        here = self.walls[z, x]
        by = ndimage.distance_transform_edt(~here) / 4
        out = []
        for ok in ((by > 0) & (by < 2.5) & (np.hypot(x - i, z - j) < 64), (by > 0) & (np.hypot(x - i, z - j) < 140)):
            k = rng.choice(np.flatnonzero(ok.ravel()), many // 2)
            u, v = x.ravel()[k] + rng.uniform(0, 1, len(k)), z.ravel()[k] + rng.uniform(0, 1, len(k))
            out.append(np.stack([u / 4 - W / 2, self.ground[z.ravel()[k], x.ravel()[k]] + rng.uniform(1.2, 2.9, len(k)), v / 4 - D / 2], -1))
        # Where one can walk in, eyes are inside as well: half of them, and nearly all for what is only seen from there.
        floors = [(p, s) for p in self.placed if p.thing < 0 and not p.tree and np.allclose(p.at, me.at) for s in p.info.get("floors", []) if s["kind"] != "snow"]
        if floors:
            q = [p.put(np.array([[*v, s["z"]] for v in s["poly"]], float)) for p, s in floors]
            size = np.array([np.ptp(v[:, 0]) * np.ptp(v[:, 2]) for v in q])
            inside = []
            for k in rng.choice(len(q), many * (6 if me.info.get("floors") else 1), p=size / size.sum()):
                # Three corners at random and a spot between them: near enough for floors that are not stars.
                a = q[k][rng.choice(len(q[k]), 3, replace=False)]
                w = rng.dirichlet((1, 1, 1))
                inside.append(w @ a + (0, rng.uniform(1.1, 1.8), 0))
            out.append(np.array(inside))
        return np.concatenate(out).astype(np.float32)


def away(at: np.ndarray, me) -> float:
    return float(np.hypot((at[0] - me.at[0] + W / 2) % W - W / 2, (at[2] - me.at[2] + D / 2) % D - D / 2))


def shapes(street: Street, me) -> dict[str, Solid]:
    """What casts shade on a house: itself near or far, and what stands within 80 m."""
    close = [p for p in street.placed if away(p.at, me) < 80]
    # A house and its inside stand in each other's light, so both are taken as they are.
    here = {p.asset for p in close if p.thing < 0 and not p.tree and np.allclose(p.at, me.at)}
    return {part: solid(close, near=here if part == "near" else set(), whose=me) for part in ("near", "far")}


class Clock(dict):
    def __init__(self) -> None:
        super().__init__()
        self.last = time.time()

    def lap(self, name: str) -> None:
        wp.synchronize_device(CARD)
        now = time.time()
        self[name] = round(now - self.last, 1)
        self.last = now


def light(street: Street, me, solids: dict[str, Solid], quick: bool, clock: Clock) -> dict[str, tuple]:
    """Everything the card has to do for one house: for near and far (straight light a and b, bounced light, which texels lie on it, where, which way)."""
    lamps = street.lamps
    tvs = [replace(one, rgb=np.array([one.rgb.max(), 0, 0])) for one in lamps if one.kind == "tv" and one.circuit == me.circuit]
    tv = rays.tree(tvs or [replace(lamps[0], at=me.at + (0, 1, 0), rgb=np.array([1e-9] * 3), kind="tv", buried=0.0)], 0.06, 0.05)
    # As the television's: one number, for all of it has the colour of a flame. Whoever has none gets a light of nothing.
    burning = [replace(one, rgb=np.array([one.rgb.max(), 0, 0])) for one in lamps if one.kind in FLAMES and one.circuit == me.circuit]
    fire = rays.tree(burning or [replace(lamps[0], at=me.at + (0, 1, 0), rgb=np.array([1e-9] * 3), kind="fire", buried=0.0)], 0.06, 0.002, 0.002)
    own = [one for one in lamps if one.buried > 0 and away(one.at, me) < 20]
    arr = lambda v, k: wp.array(v, dtype=k, device=CARD)
    snow_at = arr(np.array([one.at for one in own], np.float32).reshape(-1, 3), wp.vec3)
    snow_much = arr(np.array([pale(one.rgb) * one.buried / SNOW for one in own], np.float32).reshape(-1, 3), wp.vec3)
    eyes = arr(street.eyes(me), wp.vec3)
    cloth = np.array([k == "cloth" for k in KIND])
    got = {}
    for part, size in sizes(me):
        s, a = solids[part], me.parts[part]
        mesh = rays.mesh(s)
        what = np.where(cloth[a["mat"]], 2, np.where(a["mat"] == NAMES.index("snow"), 3, 1)).astype(np.uint8)
        pos, index = arr(me.put(a["pos"]).astype(np.float32), wp.vec3), arr(a["index"].astype(np.int32).ravel(), int)
        nrm, kind = arr(me.way(a["nrm"]).astype(np.float32), wp.vec3), arr(what, wp.uint8)
        faces_ = len(a["index"])
        # Some faces were laid the wrong way round: they look into their own wall, and the side one sees would stay black. They are lit on the other.
        room = wp.zeros((faces_, 2), dtype=float, device=CARD)
        wp.launch(sides, (faces_, 2), [mesh.id, pos, index], [room], device=CARD)
        room = room.numpy()
        out = wp.zeros(faces_, dtype=float, device=CARD)
        wp.launch(looks_out, faces_, [mesh.id, pos, index], [out], device=CARD)
        # Unless it has open room before it and somebody can see it from there.
        front = wp.zeros(faces_, dtype=wp.uint8, device=CARD)
        wp.launch(in_sight, faces_, [mesh.id, pos, index, kind, wp.zeros(faces_, dtype=wp.uint8, device=CARD), eyes, 400], [front], device=CARD)
        front = (front.numpy() > 0) & (out.numpy() >= 0.015)
        turned = arr(((room[:, 0] < 0.12 * room[:, 1]) & (room[:, 1] > 0.4) & ~front).astype(np.uint8), wp.uint8)
        if (wrong := (room[:, 0] < 0.12 * room[:, 1]) & (room[:, 1] > 0.4)).any():
            print(f"{part}: {int((wrong & ~front).sum())} faces lie the wrong way round, {int((wrong & front).sum())} only seemed to", flush=True)
        sight = wp.zeros(faces_, dtype=wp.uint8, device=CARD)
        wp.launch(in_sight, faces_, [mesh.id, pos, index, kind, turned, eyes, 400], [sight], device=CARD)
        st = arr(np.c_[a["light"], np.zeros(len(a["light"]))].astype(np.float32), wp.vec3)
        flat = wp.Mesh(points=st, indices=index, bvh_constructor="sah", bvh_leaf_size=2)
        face, bary = wp.zeros((size, size), dtype=int, device=CARD), wp.zeros((size, size), dtype=wp.vec2, device=CARD)
        wp.launch(lay, (size, size), [flat.id, size, 1.5 / size], [face, bary], device=CARD)
        faces, bary = face.numpy(), bary.numpy()
        there = faces >= 0
        seen = there & (sight.numpy() > 0)[np.maximum(faces, 0)]
        where, way = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32)
        p_, w_ = wp.zeros(int(there.sum()), dtype=wp.vec3, device=CARD), wp.zeros(int(there.sum()), dtype=wp.vec3, device=CARD)
        wp.launch(places, len(p_), [pos, nrm, index, turned, arr(faces[there], int), arr(bary[there], wp.vec2)], [p_, w_], device=CARD)
        where[there], way[there] = p_.numpy(), w_.numpy()
        # What nobody can see still sends light on: one texel in each square of 4 stands for its hidden neighbours.
        hidden = blocks(there & ~seen, 4)[..., 0]
        some, first = hidden.any(-1), hidden.argmax(-1)
        jj, ii = np.nonzero(some)
        jj, ii = jj * 4 + first[some] // 4, ii * 4 + first[some] % 4
        work = seen.copy()
        work[jj, ii] = True
        share = seen.sum() / there.sum()
        order = together(where[work], way[work])
        face, bary = arr(faces[work][order], int), arr(bary[work][order], wp.vec2)
        clock.lap(f"{part} laid out")
        n_, step = int(work.sum()), 1 << 18
        flats = [np.zeros((n_, n), np.float32) for n in (4, 2)]
        for at in range(0, n_, step):
            n = min(step, n_ - at)
            bufs = [wp.zeros(n, dtype=k, device=CARD) for k in (wp.vec4, wp.vec2)]
            wp.launch(texels, n, [mesh.id, street.trees["inside" if size > 2048 else part], tv, fire, pos, nrm, st, index, kind, turned, snow_at, snow_much, face, bary, at, 1 / size, 1 if quick else 2, 4 if size <= 2048 else 8 if os.environ.get("FINAL") else 5], bufs, device=CARD)
            for o, b in zip(flats, bufs):
                o[at : at + n] = b.numpy()
        outs = []
        for v in flats:
            o = np.zeros((size, size, v.shape[1]), np.float32)
            back = np.empty_like(v)
            back[order] = v
            o[work] = back
            stand = np.zeros((*some.shape, v.shape[1]), np.float32)
            stand[some] = o[jj, ii]
            rest = np.nonzero(there & ~seen)
            o[rest] = stand[rest[0] // 4, rest[1] // 4]
            outs.append(o)
        if size > 2048:  # the sky through a window, and what a screen throws, come from so few rays that dim walls were all grain
            outs[1][:] = denoise(np.pad(outs[1], ((0, 0), (0, 0), (0, 1))), seen, where, way, 0.07)[..., :2] + np.where(seen[..., None], 0, outs[1])
        clock.lap(f"{part} straight, {share:.0%} of {there.sum() / 1e6:.1f} M texels in sight")
        soft = bounces(s, mesh, st, index, *outs, where, way, there, seen, cloth[a["mat"][a["index"][np.maximum(faces, 0), 0]]], street.outside, quick)
        clock.lap(f"{part} bounced")
        got[part] = (*outs, soft, there, where, way)
    return got


def finish(me, asset: str, got: dict[str, tuple], clock: dict, quick: bool, cycles: Path | None = None) -> str:
    """Adds up and writes a house's pictures. Without `cycles`, a folder of what Cycles baked, it needs no card and can run beside the next house."""
    most = {}
    for part, size in sizes(me):
        a, b, soft, there, where, way = got[part]
        half = there.reshape(size // 2, 2, size // 2, 2).any((1, 3))
        electric, rest = a[..., :3].copy(), np.stack([b[..., 1], a[..., 3], b[..., 0]], -1)
        round_ = soft
        if cycles:
            small, n_small = halve(np.concatenate([where, there[..., None]], -1)), halve(way)
            place = small[..., :3] / np.maximum(small[..., 3:], 1e-9)
            n_small = n_small / np.maximum(np.linalg.norm(n_small, axis=-1, keepdims=True), 1e-9)
            baked = [np.load(cycles / f"{part}_{g}.npy") for g in (0, 1)]
            baked[1] = baked[1][..., [2, 0, 1]]
            round_ = [fill(denoise(np.maximum(v, 0), half, place, n_small), half) for v in baked]
            for k, name in enumerate(("electric rgb", "sky, sodium, television")):
                o, c = soft[k][half], round_[k][half]
                bright = c > 0.35 * np.percentile(c, 99, axis=0)
                lit = [float(np.median(o[bright[:, j], j] / c[bright[:, j], j])) for j in range(3)]
                print(f"  {part}, {name}, bounced: ours over Cycles {(o.sum(0) / np.maximum(c.sum(0), 1e-9)).round(3)}, where it is bright, median {np.round(lit, 3)}", flush=True)
        electric += grow(round_[0], size)
        rest += grow(round_[1], size)
        electric = fill(electric, there)
        rest = fill(halve(np.where(there[..., None], rest, 0)) / np.maximum(there.reshape(size // 2, 2, size // 2, 2).mean((1, 3)), 1e-9)[..., None], half)
        for which, v, on in (("a", electric, there), ("b", rest, half)):
            top = np.maximum(np.percentile(v[on], 99.95, axis=0), 1e-6)
            most[f"{part}_{which}"] = [round(float(x), 7) for x in top]
            png(LIGHT / f"{asset}_{part}_{which}.png", np.round(np.sqrt(np.clip(v / top, 0, 1)) * 65535)[::-1])
    lamp = next((x for x in me.info["lamps"] if x["kind"] == "tv"), None)
    television = (np.array(lamp["color"]) / max(lamp["color"])).round(4).tolist() if lamp else [0.35, 0.55, 1.0]
    (LIGHT / f"{asset}.json").write_text(json.dumps({"most": most, "hash": {k: mark(me.parts[k]) for k in ("near", "far")}, "television": television, "sodium": [1, 0.26, 0], "flames": True, "seconds": dict(clock),
                                                      "cycles": cycles is not None, "quick": quick}, indent=1))
    return f"{asset}: written"


def by_cycles(street: Street, me, asset: str, quick: bool) -> Path:
    """Has Cycles bake what comes by way of other surfaces, unless it did so before for this very shape."""
    folder = LIGHT / "work" / asset
    folder.mkdir(parents=True, exist_ok=True)
    stamp, known = " ".join(mark(me.parts[k]) for k in ("near", "far")), folder / "baked.txt"
    if known.exists() and known.read_text() == stamp:
        print("  Cycles has baked this very shape before: taken as it is", flush=True)
        return folder
    known.unlink(missing_ok=True)
    (folder / "job.json").write_text(json.dumps(job(street.placed, street.lamps, me, asset, quick, folder)))
    # On a machine shared with others it may be shot by mistake: once more, then give up.
    if bake(folder).wait() and bake(folder).wait():
        raise RuntimeError(f"Blender failed: {folder / 'blender.log'}")
    known.write_text(stamp)
    return folder


def main() -> None:
    args, t0 = sys.argv[1:], time.time()
    quick, cycles, swap = "--quick" in args, "--cycles" in args, {}
    if "--as" in args:
        k = args.index("--as")
        swap[args[0]] = args[k + 1]
        del args[k : k + 2]
    street = Street(swap)
    todo, failed = [], []
    for lot in (a for a in args if not a.startswith("--")):
        asset = swap.get(lot, lot)
        me = next((p for p in street.placed if p.asset == asset and p.thing < 0 and not p.tree), None)
        if me is None or not (KIT / f"{asset}.npz").exists():
            print(f"{asset}: not built yet, left out", flush=True)
        else:
            todo.append((asset, me))
    print(f"ready in {time.time() - t0:.0f} s, {len(todo)} houses", flush=True)
    # The next house's triangles are gathered and the last one's pictures written while the card is busy with this one.
    with ThreadPoolExecutor(1) as before, ThreadPoolExecutor(2) as after:
        coming = {asset: None for asset, _ in todo}
        written = []
        for k, (asset, me) in enumerate(todo):
            clock = Clock()
            try:
                solids = (coming[asset] or before.submit(shapes, street, me)).result()
                if k + 1 < len(todo):
                    coming[todo[k + 1][0]] = before.submit(shapes, street, todo[k + 1][1])
                clock.lap("waiting for triangles")
                got = light(street, me, solids, quick, clock)
                coming.pop(asset)
                print(f"{asset}: {sum(clock.values()):.0f} s on the card; " + ", ".join(f"{n} {v}" for n, v in clock.items()), flush=True)
                written.append((asset, after.submit(finish, me, asset, got, clock, quick)))
                # Two finished houses may wait to be written, no more: each holds 300 MB.
                if len(written) > 2:
                    written[-3][1].result()
                if cycles and sizes(me)[0][1] == 2048:  # Cycles bakes at one size only
                    written[-1][1].result()
                    finish(me, asset, got, clock, quick, by_cycles(street, me, asset, quick))
            except Exception as e:  # noqa: BLE001  one broken house must not leave the others dark
                failed.append(asset)
                print(f"{asset}: Error, {e!r}", flush=True)
        for asset, w in written:
            if (e := w.exception()) is not None:
                failed.append(asset)
                print(f"{asset}: Error in writing, {e!r}", flush=True)
    print(f"{len(todo) - len(set(failed))} houses in {time.time() - t0:.0f} s, {wp.get_mempool_used_mem_high(CARD) / 1e6:.0f} MB on the card" + (f"; FAILED: {', '.join(sorted(set(failed)))}" if failed else ""), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
