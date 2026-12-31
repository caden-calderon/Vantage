# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""Light on every corner of everything that stands about (plan.json's `things`), each where it stands. Needs air.py's ground and air for what comes by way of other surfaces.

usage: ~/.cache/vantage-agents/gpu uv run tools/light/things.py [--all] [ASSET or NUMBER ...]       without names what is new, has another shape or stands elsewhere; --all: everything, as after air.py

out/light/things/SPOT.npz        SPOT is what it is and where it stands, world.spot(). near, far: float16 (corners, 5): electric rgb, sky (1 is all of it), sodium, for each corner of the mesh
                                 in the .blend. Only corners that tools/kit/export.py kept are worked out (its PART_corner); the others hold the thing's mean.
out/light/things.json            {SPOT: {"near": hash, "far": hash}}: the first 16 letters of sha1 over PART_pos and PART_corner of out/kit/ASSET.npz, as bytes one after the other.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rays
from air import bounced, ground_at, texture
from rays import CARD, Tree, direct, from_snow, look, over, together

from world import LIGHT, NAMES, SNOW, everything, glow, heights, lights, mark, solid

wp.set_module_options({"enable_backward": False})


@wp.kernel
def corners(id: wp.uint64, t: Tree, h: wp.array2d(dtype=float), kind: wp.array(dtype=wp.uint8), tone: wp.array(dtype=wp.vec3), ground: wp.array2d(dtype=wp.vec4), sky: wp.array2d(dtype=float),
            air: wp.Texture3D, airsky: wp.Texture3D, at: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), wide: wp.array(dtype=float), snow: wp.array(dtype=wp.uint8), snow_at: wp.array(dtype=wp.vec3),
            snow_much: wp.array(dtype=wp.vec3), side: int, light: wp.array(dtype=wp.vec4), open: wp.array(dtype=float)):
    i = wp.tid()
    rng = wp.rand_init(23, i)
    n = nrm[i]
    p = at[i] + n * 0.006
    # What is sunk in the snow is lit as at its surface.
    level = ground_at(h, p[0], p[2]) + 0.02
    if p[1] < level:
        p = wp.vec3(p[0], level, p[2])
    sum = direct(id, t, p, n, 1.0, wide[i] * wide[i], 0.006, wp.rand_init(29, i)).light
    if snow[i] > wp.uint8(0) and snow_at.shape[0] > 0:
        g = from_snow(at[i], n, snow_at, snow_much, wide[i] * 0.5)
        sum += wp.vec4(g[0], g[1], g[2], 0.0)
    more = wp.vec4()
    free = wp.float32(0.0)
    for a in range(side):
        for b in range(side):
            hit = look(id, p, over(n, (float(a) + wp.randf(rng)) / float(side), (float(b) + wp.randf(rng)) / float(side)), 70.0)
            if hit.face < 0:
                free += 1.0
            else:
                v, s = bounced(id, hit, kind, tone, ground, sky, air, airsky)
                more += v
                free += s
    f = 1.0 / float(side * side)
    light[i] = sum + more * f
    open[i] = free * f


def spans(part: dict[str, np.ndarray]) -> np.ndarray:
    """How near a bulb may count as being, for each corner: a third of the edges that meet there. What a corner holds is stretched over its triangles, and a spark on one end of a wire
    would make all of the wire glow."""
    p, f = part["pos"], part["index"].astype(np.int64)
    long = np.stack([np.linalg.norm(p[f[:, k]] - p[f[:, (k + 1) % 3]], axis=1) for k in range(3)], 1)
    at = np.stack([(long[:, k] + long[:, k - 1]) / 2 for k in range(3)], 1).ravel()
    n = len(p)
    return np.clip(0.33 * np.bincount(f.ravel(), at, n) / np.maximum(np.bincount(f.ravel(), minlength=n), 1), 0.01, 0.15).astype(np.float32)


def points(part: dict[str, np.ndarray], many: int, rng: np.random.Generator) -> np.ndarray:
    """(many, corners, 3): places on the faces round each corner, a little way in: a corner itself often sits inside the next thing."""
    pos, index = part["pos"].astype(np.float64), part["index"].astype(np.int64)
    n = len(pos)
    flat = index.ravel()
    order = np.argsort(flat, kind="stable")
    first = np.searchsorted(flat[order], np.arange(n))
    count = np.maximum(np.bincount(flat, minlength=n), 1)
    out = []
    for k in range(many):
        pick = order[np.minimum(first + (k + rng.integers(0, 2, n)) % count, len(order) - 1)]
        tri = index[pick // 3]
        mid = pos[tri].mean(1) - pos
        far = np.linalg.norm(mid, axis=1, keepdims=True)
        out.append(pos + mid * np.minimum(0.45, 0.1 / np.maximum(far, 1e-6)) * rng.uniform(0.5, 1, (n, 1)))
    return np.stack(out)


def main() -> None:
    want, t0 = [a for a in sys.argv[1:] if not a.startswith("--")], time.time()
    if not (LIGHT / "air.npz").exists():
        raise SystemExit("tools/light/air.py first")
    placed = everything()
    todo = [p for p in placed if p.thing >= 0 and (not want or p.asset in want or str(p.thing) in want)]
    f = LIGHT / "things.json"
    if not want and "--all" not in sys.argv and f.exists():
        old = json.loads(f.read_text())
        todo = [p for p in todo if not (LIGHT / f"things/{p.spot}.npz").exists() or any(old.get(p.spot, {}).get(k) != mark(p.parts[k]) for k in ("near", "far") if k in p.parts)]
        if not todo:
            return print("things: nothing new")
    if not todo:
        raise SystemExit("nothing to do: none of that is built yet")
    lamps = lights(placed)
    tree = rays.tree(lamps, 0.1, 0.02, 0.015)
    own = [one for one in lamps if one.buried > 0]
    snow_at = wp.array(np.array([one.at for one in own], np.float32).reshape(-1, 3), dtype=wp.vec3, device=CARD)
    snow_much = wp.array(np.array([glow(one.rgb) * one.buried / SNOW for one in own], np.float32).reshape(-1, 3), dtype=wp.vec3, device=CARD)
    g, a = np.load(LIGHT / "ground.npz"), np.load(LIGHT / "air.npz")
    e = g["ground"].astype(np.float32)
    ground, sky = wp.array(e[..., [0, 1, 2, 4]], dtype=wp.vec4, device=CARD), wp.array(e[..., 3], dtype=float, device=CARD)
    air, airsky = texture(a["air"]), texture(a["sky"] / 255.0)
    h = wp.array(heights(), dtype=float, device=CARD)
    folder = LIGHT / "things"
    folder.mkdir(exist_ok=True)
    note = LIGHT / "things.json"
    known = json.loads(note.read_text()) if note.exists() else {}
    print(f"  gathered: {time.time() - t0:.0f} s", flush=True)
    results: dict[int, dict] = {p.thing: {} for p in todo}
    total = 0
    houses = {p.asset for p in placed if p.thing < 0 and not p.tree}
    for part in ("near", "far"):
        s = solid(placed, near=houses | ({p.asset for p in placed if not p.tree} if part == "near" else set()))
        mesh = rays.mesh(s)
        kind, tone = wp.array(s.kind, dtype=wp.uint8, device=CARD), wp.array(s.albedo, dtype=wp.vec3, device=CARD)
        print(f"  {part} ready: {time.time() - t0:.0f} s", flush=True)
        # All things in one batch, neighbours side by side: rays that go the same way go much faster.
        many = 6 if part == "near" else 8
        shapes = [p.parts.get(part, p.parts["near"]) for p in todo]
        at = np.concatenate([p.put(points(m, many, np.random.default_rng(p.thing))).reshape(-1, 3) for p, m in zip(todo, shapes)]).astype(np.float32)
        nrm = np.concatenate([np.tile(p.way(m["nrm"]), (many, 1)) for p, m in zip(todo, shapes)]).astype(np.float32)
        wide = np.concatenate([np.tile(spans(m), many) for m in shapes])
        snowy = np.concatenate([np.tile(m["mat"] == NAMES.index("snow"), many) for m in shapes]).astype(np.uint8)
        order = together(at, nrm)
        got, step = np.empty((len(at), 5), np.float32), 1 << 18
        for first in range(0, len(at), step):
            k = order[first : first + step]
            light, free = wp.zeros(len(k), dtype=wp.vec4, device=CARD), wp.zeros(len(k), dtype=float, device=CARD)
            wp.launch(corners, len(k), [mesh.id, tree, h, kind, tone, ground, sky, air, airsky, wp.array(at[k], dtype=wp.vec3, device=CARD), wp.array(nrm[k], dtype=wp.vec3, device=CARD),
                                        wp.array(wide[k], dtype=float, device=CARD), wp.array(snowy[k], dtype=wp.uint8, device=CARD), snow_at, snow_much, 3], [light, free], device=CARD)
            got[k] = np.c_[light.numpy(), free.numpy()]
        done = 0
        for p, m in zip(todo, shapes):
            n = len(m["pos"])
            v = got[done : done + many * n].reshape(many, n, 5).mean(0)[:, [0, 1, 2, 4, 3]]
            done += many * n
            # Corners that differ only in their texture's place or tint are one spot, and must not show a seam.
            _, same = np.unique(np.c_[np.round(m["pos"] * 2000), np.round(m["nrm"] * 4)].astype(np.int64), axis=0, return_inverse=True)
            same = same.ravel()
            c = np.bincount(same)
            v = np.stack([np.bincount(same, v[:, k]) / c for k in range(5)], -1)[same]
            # Rows nobody filled get the thing's mean, so that a mean over all rows is one of light and not of gaps.
            out = np.tile(v.mean(0).astype(np.float16), (int(m["corner"].max()) + 1, 1))
            out[m["corner"]] = v
            results[p.thing][part] = out
            total += n
            known.setdefault(f"{p.spot}", {})[part] = mark(m)
    for p in todo:
        np.savez(folder / f"{p.spot}.npz", **results[p.thing])
    note.write_text(json.dumps(known, indent=1))
    print(f"{len(todo)} things, {total} corners in {time.time() - t0:.0f} s, {wp.get_mempool_used_mem_high(CARD) / 1e6:.0f} MB on the card")


if __name__ == "__main__":
    main()
