# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy", "scipy", "pillow", "numba", "warp-lang==1.20.1"]
# ///
"""Light on the ground and in the air, from every bulb and lamp of the plan, by shadow rays on the graphics card.

usage: ~/.cache/vantage-agents/gpu uv run tools/light/air.py [--stand-ins] [--quick | --careful]
--stand-ins: what is not built yet is taken as tools/pack.py stands in for it; otherwise it is left out, and named. --quick: fewer rays. --careful: more.

out/light/ground.npz    ground float16 (8 D, 8 W, 5)   light on the snow: electric rgb, sky (1 is all of it), sodium; row 0 at z = -D/2, column 0 at x = -W/2, texel centres
                        toward float16 (4 D, 4 W, 8)    where electric light comes from (x, z, up; unit) and how evenly from all round (0 one way, 1 all); then the same for sodium
                        shares uint8 (D, W, 3)       electric light alone: the two strongest circuits (0 none, 1 to 13 the lots, 14 the park, 20 the little tree in the woods), and the first one's share of
                                                         the two, over 255. As src/world/power.ts mixes them.
                        shares_all uint8 (D, W, 3)   the same with the street lamps (15 on) among them, and the first's share of all the light there is
                        cover float16 (4 D, 4 W)        height of the lowest roof over the spot (indoors: of the topmost), inf where the sky is open
out/light/air.npz       air float16 (32, D, W, 4)    light passing through: electric rgb, sodium; cells of 0.6 m from y = -1.2, then z, then x
                        sky uint8 (32, D, W)         how much of the sky each cell sees, over 255
out/light/air.json      how it was made. Units: world.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rays
from rays import CARD, Tree, ball, direct, look, over

from world import LIGHT, SNOW, D, W, everything, heights, indoors, lights, solid

wp.set_module_options({"enable_backward": False})
FINE, NX, NZ = 8, int(W * 8), int(D * 8)
AX, AZ, AY, LOW, TALL = int(W), int(D), 32, -1.2, 0.6
UP = rays.UP
PI = rays.PI
TW, TD = rays.TW, rays.TD
LUM = np.array([0.2126, 0.7152, 0.0722])


@wp.func
def ground_at(h: wp.array2d(dtype=float), x: float, z: float) -> float:
    """Height, from cells of 1/4 m."""
    u, v = (x + TW * 0.5) * 4.0 - 0.5, (z + TD * 0.5) * 4.0 - 0.5
    i, j = int(wp.floor(u)), int(wp.floor(v))
    a, b = u - float(i), v - float(j)
    nz, nx = h.shape[0], h.shape[1]
    i0, i1, j0, j1 = (i + nx) % nx, (i + 1 + nx) % nx, (j + nz) % nz, (j + 1 + nz) % nz
    return (h[j0, i0] * (1.0 - a) + h[j0, i1] * a) * (1.0 - b) + (h[j1, i0] * (1.0 - a) + h[j1, i1] * a) * b


@wp.func
def ground_normal(h: wp.array2d(dtype=float), x: float, z: float) -> wp.vec3:
    e = 0.2
    return wp.normalize(wp.vec3(ground_at(h, x - e, z) - ground_at(h, x + e, z), 2.0 * e, ground_at(h, x, z - e) - ground_at(h, x, z + e)))


@wp.kernel
def ground_direct(id: wp.uint64, t: Tree, h: wp.array2d(dtype=float), row: int, per: int, many: int, light: wp.array2d(dtype=wp.vec4), e: wp.array2d(dtype=wp.vec4), s: wp.array2d(dtype=wp.vec4),
                  each: wp.array3d(dtype=float), fine: wp.array2d(dtype=wp.uint8)):
    j, i = wp.tid()
    if per == FINE and fine[(row + j) / 8, i / 8] == wp.uint8(0):
        return
    rng = wp.rand_init(911, (row + j) * NX + i)
    sum = wp.vec4()
    te, ts = wp.vec4(), wp.vec4()
    tally = rays.Each()
    for k in range(many):
        x = (float(i) + (float(k % 2) + wp.randf(rng)) * 0.5) / float(per) - TW * 0.5
        z = (float(row + j) + (float((k / 2 + k) % 2) + wp.randf(rng)) * 0.5) / float(per) - TD * 0.5
        n = ground_normal(h, x, z)
        p = wp.vec3(x, ground_at(h, x, z), z) + n * 0.02
        g = direct(id, t, p, n, 1.0, 0.0004, 0.05, wp.rand_init(int(rng) + 77 * k, i))
        sum += g.light
        te += wp.vec4(g.toward[0], g.toward[2], g.toward[1], g.all)
        ts += wp.vec4(g.toward_s[0], g.toward_s[2], g.toward_s[1], g.all_s)
        tally += g.each
    f = 1.0 / float(many)
    light[j, i] = sum * f
    e[j, i] = te * f
    s[j, i] = ts * f
    if per != FINE:
        for c in range(rays.CIRCUITS):
            wp.atomic_add(each, (row + j) / per, i / per, c, tally[c])


@wp.func
def in_air(a: wp.Texture3D, p: wp.vec3) -> wp.vec4:
    return wp.texture_sample(a, wp.vec3(p[0] / TW + 0.5, p[2] / TD + 0.5, (p[1] - LOW) / (TALL * float(AY))), dtype=wp.vec4)


@wp.func
def bounced(id: wp.uint64, h: rays.Hit, kind: wp.array(dtype=wp.uint8), tone: wp.array(dtype=wp.vec3), ground: wp.array2d(dtype=wp.vec4), sky: wp.array2d(dtype=float), air: wp.Texture3D, airsky: wp.Texture3D):
    """Light leaving the surface a ray came to, over that of a white one: rgb, sodium; and sky. On the ground as worked out there; elsewhere half of what passes through the air in front of it,
    which is what a wall gets on average from one lamp."""
    a = tone[h.face]
    v = wp.vec4()
    s = 0.0
    if kind[h.face] == wp.uint8(0):
        i = wp.clamp(int((h.at[0] + TW * 0.5) * float(FINE)), 0, NX - 1)
        j = wp.clamp(int((h.at[2] + TD * 0.5) * float(FINE)), 0, NZ - 1)
        v = ground[j, i]
        s = sky[j, i]
    else:
        q = h.at + h.normal * 0.45
        v = in_air(air, q) * 0.5
        s = 0.5 * wp.texture_sample(airsky, wp.vec3(q[0] / TW + 0.5, q[2] / TD + 0.5, (q[1] - LOW) / (TALL * float(AY))), dtype=float)
        if kind[h.face] == wp.uint8(2):
            v = v * 0.45 + in_air(air, h.at - h.normal * 0.45) * 0.275
    return wp.vec4(v[0] * a[0], v[1] * a[1], v[2] * a[2], v[3] * (0.8 * a[0] + 0.2 * a[1])), s * a[2]


@wp.kernel
def ground_round(id: wp.uint64, h: wp.array2d(dtype=float), kind: wp.array(dtype=wp.uint8), tone: wp.array(dtype=wp.vec3), ground: wp.array2d(dtype=wp.vec4), sky: wp.array2d(dtype=float),
                 air: wp.Texture3D, airsky: wp.Texture3D, row: int, per: int, side: int, turn: int, light: wp.array2d(dtype=wp.vec4), seen: wp.array2d(dtype=float), lost: wp.array2d(dtype=float),
                 fine: wp.array2d(dtype=wp.uint8)):
    """What comes to the ground by way of other things, and how much of the sky is open. lost: spots inside something."""
    j, i = wp.tid()
    if per == FINE and fine[(row + j) / 8, i / 8] == wp.uint8(0):
        return
    x, z = (float(i) + 0.5) / float(per) - TW * 0.5, (float(row + j) + 0.5) / float(per) - TD * 0.5
    n = ground_normal(h, x, z)
    p = wp.vec3(x, ground_at(h, x, z), z) + n * 0.03
    rng = wp.rand_init(turn * 7919 + 5, (row + j) * NX + i)
    sum = wp.vec4()
    open, inside = wp.float32(0.0), wp.float32(0.0)
    for a in range(side):
        for b in range(side):
            d = over(n, (float(a) + wp.randf(rng)) / float(side), (float(b) + wp.randf(rng)) / float(side))
            hit = look(id, p, d, 70.0)
            if hit.face < 0:
                open += 1.0
            else:
                if hit.back == 1 and kind[hit.face] == wp.uint8(1):
                    inside += 1.0
                v, s = bounced(id, hit, kind, tone, ground, sky, air, airsky)
                sum += v
                open += s
    f = 1.0 / float(side * side)
    light[j, i] = sum * f
    seen[j, i] = open * f
    lost[j, i] = inside * f


@wp.kernel
def air_direct(id: wp.uint64, t: Tree, h: wp.array2d(dtype=float), house: wp.array2d(dtype=wp.uint8), top: wp.array2d(dtype=float), layer: int, most: int, light: wp.array2d(dtype=wp.vec4),
               inner: wp.array2d(dtype=wp.vec4), weight: wp.array2d(dtype=float), fine: wp.array2d(dtype=wp.uint8)):
    """Light through a cell, from points spread in it. What lies under the ground does not count, what lies in a house is kept apart."""
    j, i = wp.tid()
    rng = wp.rand_init(layer * 131 + 3, j * AX + i)
    many = most
    if layer > 18 or fine[j, i] == wp.uint8(0):
        # Where nobody would see the difference, one cell stands for four.
        if i % 2 == 1 or j % 2 == 1:
            return
        many = 3
    out, within = wp.vec4(), wp.vec4()
    a, b = wp.float32(0.0), wp.float32(0.0)
    for k in range(many):
        x = float(i) + wp.frac((float(k) + 0.5) * 0.7549 + wp.randf(rng) * 0.3) - TW * 0.5
        z = float(j) + wp.frac((float(k) + 0.5) * 0.5698 + wp.randf(rng) * 0.3) - TD * 0.5
        y = LOW + TALL * (float(layer) + (float(k) + wp.randf(rng)) / float(many))
        if y < ground_at(h, x, z) + 0.03:
            continue
        g = direct(id, t, wp.vec3(x, y, z), UP, 0.0, 0.12, 0.0, wp.rand_init(int(rng) + 31 * k, i))
        c, r = int((x + TW * 0.5) * 4.0), int((z + TD * 0.5) * 4.0)
        if house[r, c] > wp.uint8(0) and y < top[r, c]:
            within += g.light
            b += 1.0
        else:
            out += g.light
            a += 1.0
    light[j, i] = out / wp.max(a, 1.0)
    inner[j, i] = within / wp.max(b, 1.0)
    weight[j, i] = a - 0.001 * b


@wp.kernel
def air_round(id: wp.uint64, h: wp.array2d(dtype=float), kind: wp.array(dtype=wp.uint8), tone: wp.array(dtype=wp.vec3), ground: wp.array2d(dtype=wp.vec4), sky: wp.array2d(dtype=float), air: wp.Texture3D,
              airsky: wp.Texture3D, layer: int, side: int, turn: int, light: wp.array2d(dtype=wp.vec4), seen: wp.array2d(dtype=float),
              fine: wp.array2d(dtype=wp.uint8)):
    j, i = wp.tid()
    if (layer > 18 or fine[j, i] == wp.uint8(0)) and (i % 2 == 1 or j % 2 == 1):
        return
    rng = wp.rand_init(layer * 977 + turn, j * AX + i)
    x, z = float(i) + 0.5 - TW * 0.5, float(j) + 0.5 - TD * 0.5
    p = wp.vec3(x, wp.max(LOW + TALL * (float(layer) + 0.5), ground_at(h, x, z) + 0.1), z)
    sum = wp.vec4()
    open = wp.float32(0.0)
    for a in range(side):
        for b in range(side):
            hit = look(id, p, ball((float(a) + wp.randf(rng)) / float(side), (float(b) + wp.randf(rng)) / float(side)), 70.0)
            if hit.face < 0:
                open += 1.0
            else:
                v, s = bounced(id, hit, kind, tone, ground, sky, air, airsky)
                sum += v
                open += s
    f = 1.0 / float(side * side)
    light[j, i] = sum * (4.0 * f)
    seen[j, i] = open * f


@wp.kernel
def roofs(id: wp.uint64, h: wp.array2d(dtype=float), house: wp.array2d(dtype=wp.uint8), low: wp.array2d(dtype=float), high: wp.array2d(dtype=float)):
    j, i = wp.tid()
    x, z = (float(i) + 0.5) / 4.0 - TW * 0.5, (float(j) + 0.5) / 4.0 - TD * 0.5
    y = h[j, i]
    up = wp.mesh_query_ray(id, wp.vec3(x, y + 0.3, z), UP, 40.0)
    down = wp.mesh_query_ray(id, wp.vec3(x, 40.0, z), -UP, 60.0)
    high[j, i] = 40.0 - down.t if down.result else -100.0
    low[j, i] = wp.inf
    if house[j, i] > wp.uint8(0):
        low[j, i] = high[j, i]
    elif up.result:
        low[j, i] = y + 0.3 + up.t


def texture(a: np.ndarray) -> wp.Texture3D:
    """(y, z, x, ...) as a picture in space that repeats along x and z."""
    return wp.Texture3D(a.astype(np.float32), filter_mode=wp.TextureFilterMode.LINEAR, address_mode_u=wp.TextureAddressMode.WRAP, address_mode_v=wp.TextureAddressMode.WRAP,
                        address_mode_w=wp.TextureAddressMode.CLAMP, device=CARD)


def nearest(bad: np.ndarray, *fields: np.ndarray, sampling: tuple[float, ...] | None = None) -> None:
    """Spots marked bad take the value of the nearest good one; the last two axes of `bad` go round the tile."""
    if not bad.any() or bad.all():
        return
    pad = [(0, 0)] * (bad.ndim - 2) + [(12, 12), (12, 12)]
    at = ndimage.distance_transform_edt(np.pad(bad, pad, mode="wrap"), sampling=sampling, return_distances=False, return_indices=True)
    at = at[(slice(None), *([slice(None)] * (bad.ndim - 2)), slice(12, -12), slice(12, -12))]
    at = [a - (12 if k >= bad.ndim - 2 else 0) for k, a in enumerate(at)]
    at = tuple(np.mod(a, n) for a, n in zip(at, bad.shape))
    for f in fields:
        f[bad] = f[at][bad]


def soften(a: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter(a, (sigma, sigma, 0)[: a.ndim], mode="wrap")


def main() -> None:
    args = sys.argv[1:]
    quick, careful, t0 = "--quick" in args, "--careful" in args, time.time()
    clock: dict[str, float] = {}

    def lap(name: str) -> None:
        wp.synchronize_device(CARD)
        clock[name] = round(time.time() - t0 - sum(clock.values()), 1)
        print(f"  {name}: {clock[name]} s", flush=True)

    placed = everything("--stand-ins" in args)
    lamps = lights(placed)
    if not lamps:
        raise SystemExit("nothing shines")
    lots = {p.asset for p in placed if p.info.get("house") or p.thing < 0 and not p.tree}
    s = solid(placed, near=lots, sparse=True)
    h = heights()
    house = indoors(placed, 4)
    lap("gather")
    mesh = rays.mesh(s)
    t = rays.tree(lamps, 0.12 if quick else 0.1)
    ta = rays.tree(lamps, 0.15, small=0.02)
    H = wp.array(h, dtype=float, device=CARD)
    HOUSE = wp.array(house.astype(np.uint8), dtype=wp.uint8, device=CARD)
    kind, tone = wp.array(s.kind, dtype=wp.uint8, device=CARD), wp.array(s.albedo, dtype=wp.vec3, device=CARD)
    print(f"{len(placed)} things, {len(s.index) / 1e6:.2f} M triangles, {len(lamps)} lights in {t.count} nodes", flush=True)
    lap("tree")

    low, high = wp.zeros(house.shape, dtype=float, device=CARD), wp.zeros(house.shape, dtype=float, device=CARD)
    wp.launch(roofs, house.shape, [mesh.id, H, HOUSE], [low, high], device=CARD)
    cover = low.numpy()

    # Straight light on the ground: on 1/2 m everywhere, and on 1/8 m where there is enough of it to see or something stands. In strips, so that the card stays usable for others.
    strip = 128
    each = wp.zeros((AZ, AX, rays.CIRCUITS), dtype=float, device=CARD)
    fine = wp.zeros((AZ, AX), dtype=wp.uint8, device=CARD)

    def paint(kernel, per: int, inputs: list, kinds: list, mask) -> list[np.ndarray]:
        nz, nx = int(D * per), int(W * per)
        out = [np.zeros((nz, nx, 4) if k is wp.vec4 else (nz, nx), np.float32) for k in kinds]
        bufs = [wp.zeros((strip, nx), dtype=k, device=CARD) for k in kinds]
        for row in range(0, nz, strip):
            for b in bufs:
                b.zero_()
            wp.launch(kernel, (min(strip, nz - row), nx), [*inputs[0], row, per, *inputs[1], *bufs, *mask], device=CARD)
            for o, b in zip(out, bufs):
                o[row : row + strip] = b.numpy()[: nz - row]
        return out

    def finer(coarse: np.ndarray, full: np.ndarray, sigma: float) -> np.ndarray:
        """The coarse picture where the fine one was not worth its rays."""
        k = NZ // coarse.shape[0]
        c = ndimage.gaussian_filter(coarse, (sigma, sigma, 0)[: coarse.ndim], mode="wrap")
        at = [(np.arange(n) + 0.5) / k - 0.5 for n in (NZ, NX)]
        lo = [np.floor(v).astype(int) for v in at]
        fz, fx = ((v - low_).reshape(sh).astype(np.float32) for v, low_, sh in zip(at, lo, ((-1, 1, 1)[: c.ndim], (1, -1, 1)[: c.ndim])))
        n = c.shape
        take = lambda a, b: c[np.ix_((lo[0] + a) % n[0], (lo[1] + b) % n[1])]
        big = (take(0, 0) * (1 - fx) + take(0, 1) * fx) * (1 - fz) + (take(1, 0) * (1 - fx) + take(1, 1) * fx) * fz
        m = np.repeat(np.repeat(worth, FINE, 0), FINE, 1)
        big[m] = full[m]
        return big

    straight_in = [mesh.id, t, H], [1 if quick else 4 if careful else 2]
    kinds = [wp.vec4] * 3
    rough = paint(ground_direct, 2, straight_in, kinds, [each, fine])
    bright = ndimage.gaussian_filter(rough[0] @ np.append(LUM, 0.4), 1, mode="wrap").reshape(AZ, 2, AX, 2).max((1, 3)) > 8e-5
    for p in placed:
        if not p.tree:
            r = 4 + int(np.ptp(p.parts["near"]["pos"][:, :2], axis=0).max() / 2)
            i, j = int(p.at[0] + W / 2), int(p.at[2] + D / 2)
            bright[np.ix_(np.arange(j - r, j + r + 1) % AZ, np.arange(i - r, i + r + 1) % AX)] = True
    worth = ndimage.binary_dilation(bright, iterations=2)
    fine = wp.array(worth.astype(np.uint8), dtype=wp.uint8, device=CARD)
    full = paint(ground_direct, FINE, straight_in, kinds, [each, fine])
    ground, e, st = (finer(c, f, 1.0) for c, f in zip(rough, full))
    lap(f"ground, straight ({worth.mean():.0%} of it finely)")

    air, inner, weight = np.zeros((AY, AZ, AX, 4), np.float32), np.zeros((AY, AZ, AX, 4), np.float32), np.zeros((AY, AZ, AX), np.float32)
    a, b, w = wp.zeros((AZ, AX), dtype=wp.vec4, device=CARD), wp.zeros((AZ, AX), dtype=wp.vec4, device=CARD), wp.zeros((AZ, AX), dtype=float, device=CARD)
    for k in range(AY):
        wp.launch(air_direct, (AZ, AX), [mesh.id, ta, H, HOUSE, high, k, 2 if quick else 5 if careful else 3], [a, b, w, fine], device=CARD)
        air[k], inner[k], weight[k] = a.numpy(), b.numpy(), w.numpy()
    dim = np.broadcast_to(~worth, air.shape[:3]).copy()
    dim[19:] = True

    def fours(*fields: np.ndarray) -> None:
        for f in fields:
            f[dim] = f[:, ::2, ::2].repeat(2, 1).repeat(2, 2)[dim]

    fours(air, inner, weight)
    outside = weight > 0.5
    rooms = weight < -1e-5

    def spread(fields: list[np.ndarray], where: np.ndarray, sigma: float) -> None:
        """Evens out what is left of the rays' noise, among neighbours on the same side of the walls."""
        for part in (outside, rooms & ~outside):
            m = ndimage.gaussian_filter(part.astype(np.float32), sigma, mode=("nearest", "wrap", "wrap"))
            to = part & where
            for f in fields:
                f[to] = (ndimage.gaussian_filter(np.where(part, f, 0), sigma, mode=("nearest", "wrap", "wrap")) / np.maximum(m, 1e-6))[to]

    spread(list(np.moveaxis(air, -1, 0)), dim, 1.2)
    lap("air, straight")

    sky, airsky = np.ones((NZ, NX), np.float32), np.full((AY, AZ, AX), 0.7, np.float32)
    airsky[rooms & ~outside] = 0.05
    straight, seen, lost = ground.copy(), sky, np.zeros((NZ, NX), np.float32)
    whole = np.where(outside[..., None], air, inner)
    total, glow = whole, np.zeros_like(air)
    c, dd = wp.zeros((AZ, AX), dtype=wp.vec4, device=CARD), wp.zeros((AZ, AX), dtype=float, device=CARD)
    for turn, side in enumerate((3, 4) if quick else (4, 7)):
        g, sk = wp.array(ground, dtype=wp.vec4, device=CARD), wp.array(sky, dtype=float, device=CARD)
        ta3, ts3 = texture(total), texture(airsky)
        what = [mesh.id, H, kind, tone, g, sk, ta3, ts3]
        kinds = [wp.vec4, float, float]
        rough = paint(ground_round, 2, (what, [side + turn, turn]), kinds, [fine])
        full = paint(ground_round, FINE, (what, [side, turn]), kinds, [fine]) if turn else [np.zeros((NZ, NX, 4), np.float32), np.zeros((NZ, NX), np.float32), np.zeros((NZ, NX), np.float32)]
        was, worth = worth, worth if turn else np.zeros_like(worth)
        more, seen, lost = (finer(a_, b_, 0.8) for a_, b_ in zip(rough, full))
        worth = was
        ground, sky = straight + soften(more, 1.5), seen
        g, sk = wp.array(ground, dtype=wp.vec4, device=CARD), wp.array(sky, dtype=float, device=CARD)
        for k in range(AY):
            wp.launch(air_round, (AZ, AX), [mesh.id, H, kind, tone, g, sk, ta3, ts3, k, side + 2 - turn, turn], [c, dd, fine], device=CARD)
            glow[k], airsky[k] = c.numpy(), dd.numpy()
        fours(glow, airsky)
        spread([*np.moveaxis(glow, -1, 0), airsky], np.ones_like(outside), 1.1)
        total = whole + glow
    lap("by way of snow and walls")

    # Nothing is seen of the ground inside things and houses: it takes the light just outside, so that no dark rim leaks out.
    under = np.repeat(np.repeat(house, 2, 0), 2, 1) | (lost > 0.5)
    sky = np.minimum(soften(sky, 1.2), 1.0)
    for f in (ground, sky, e, st):
        nearest(under, f)
    for lamp in lamps:  # Bulbs under the ground's own snow shine up through it.
        glow_in_snow(ground, h, lamp)
    # Light goes a few centimetres through snow before it comes out again.
    ground = soften(ground, 0.35)

    def way(v: np.ndarray, soft: np.ndarray) -> np.ndarray:
        """Straight light's direction, evened out by what comes from all round."""
        v = v.reshape(NZ // 2, 2, NX // 2, 2, 4).mean((1, 3))
        soft = soft.reshape(NZ // 2, 2, NX // 2, 2).mean((1, 3))
        v = np.stack([v[..., 0], v[..., 1], v[..., 2] + soft * 1.2, v[..., 3] + soft * 2], -1)
        v = ndimage.gaussian_filter(v, (0.7, 0.7, 0), mode="wrap")
        long = np.linalg.norm(v[..., :3], axis=-1)
        return np.concatenate([v[..., :3] / np.maximum(long, 1e-9)[..., None], np.clip(1 - long / np.maximum(v[..., 3], 1e-9), 0, 1)[..., None]], -1)

    soft = np.maximum(ground - straight, 0)
    toward = np.concatenate([way(e, soft[..., :3] @ LUM), way(st, soft[..., 3])], -1)
    tally = each.numpy()
    # A cell under a house takes the nearest one outside; bounced light follows the straight.
    for c_ in range(tally.shape[-1]):
        nearest(house.reshape(AZ, 4, AX, 4).mean((1, 3)) > 0.6, tally[..., c_])
        tally[..., c_] = ndimage.gaussian_filter(tally[..., c_], 0.6, mode="wrap")
    tally[..., 0] = 0

    def strongest(v: np.ndarray, of_all: bool) -> np.ndarray:
        best = np.argsort(-v, -1)[..., :2]
        top = np.take_along_axis(v, best, -1)
        share = top[..., 0] / np.maximum(v.sum(-1) if of_all else top.sum(-1), 1e-12)
        return np.stack([np.where(top[..., 0] > 0, best[..., 0], 0), np.where(top[..., 1] > 0, best[..., 1], 0), np.round(share * 255)], -1).astype(np.uint8)

    wired = tally.copy()
    wired[..., 15:20] = 0  # the street lamps
    shares, shares_all = strongest(wired, False), strongest(tally, True)

    solidly = ~outside
    air = air + glow
    nearest(solidly, air, airsky, sampling=(TALL, 1, 1))
    LIGHT.mkdir(parents=True, exist_ok=True)
    half = lambda v: np.clip(v, -6e4, 6e4).astype(np.float16)
    np.savez(LIGHT / "ground.npz", ground=half(np.concatenate([ground[..., :3], sky[..., None], ground[..., 3:]], -1)), toward=half(toward), shares=shares, shares_all=shares_all, cover=cover.astype(np.float16))
    np.savez(LIGHT / "air.npz", air=half(air), sky=np.round(np.clip(airsky, 0, 1) * 255).astype(np.uint8))
    lap("fill and write")
    used = wp.get_mempool_used_mem_high(CARD) if wp.is_cuda_available() else 0
    about = {"stand_ins": sorted({p.asset for p in placed if p.stand_in}), "assets": sorted({p.asset for p in placed if not p.stand_in}), "triangles": len(s.index), "lights": len(lamps), "seconds": clock,
             "card_MB": round(used / 1e6), "quick": quick}
    (LIGHT / "air.json").write_text(json.dumps(about, indent=1))
    print(f"{time.time() - t0:.0f} s, {used / 1e6:.0f} MB on the card; ground 99.9% {np.percentile(ground, 99.9, axis=(0, 1)).round(3)}, median {np.median(ground, axis=(0, 1)).round(5)}", flush=True)


def glow_in_snow(ground: np.ndarray, h: np.ndarray, lamp) -> None:
    if lamp.buried <= 0:
        return
    k = lambda v, n: np.arange(int(v * FINE) - 6, int(v * FINE) + 7) % n
    i, j = k(lamp.at[0] + W / 2, NX), k(lamp.at[2] + D / 2, NZ)
    level = h[int((lamp.at[2] + D / 2) * 4) % h.shape[0], int((lamp.at[0] + W / 2) * 4) % h.shape[1]]
    deep = level - lamp.at[1]
    if deep < 0:
        return
    dx, dz = (i + 0.5) / FINE - W / 2 - lamp.at[0], (j + 0.5) / FINE - D / 2 - lamp.at[2]
    v = through_snow(np.sqrt(dx[None] ** 2 + dz[:, None] ** 2 + deep**2), np.full((13, 13), deep)) * lamp.buried / SNOW
    ground[np.ix_(j, i)] += (v[..., None] * np.append(lamp.rgb, 0) if lamp.kind != "sodium" else 0)


def through_snow(far: np.ndarray, deep: np.ndarray, reach: float = 0.09) -> np.ndarray:
    """Light coming out of snow at a point `far` from a bulb of 1 that lies `deep` under the surface: spread by the snow like heat, and slowly eaten by it."""
    z, r = np.maximum(deep, 0.02), np.maximum(far, 0.022)
    return z / (2 * np.pi * r**3) * (1 + r / reach) * np.exp(-r / reach)


if __name__ == "__main__":
    main()
