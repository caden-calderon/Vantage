"""Rays on the graphics card (warp): what lights a point, straight from every bulb and by way of what stands round it.

The tile repeats: a ray that leaves on one side comes in on the other, and a light is taken at its nearest copy. Lights sit in a tree, one branch for each circuit; far off, a
branch stands for all its bulbs, and the shadow ray goes to one of them drawn by strength.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np

# NixOS keeps the card's driver where nothing looks for it: loaded here by hand, warp finds it by name.
if (driver := Path("/run/opengl-driver/lib/libcuda.so.1")).exists():
    ctypes.CDLL(str(driver), mode=ctypes.RTLD_GLOBAL)
import warp as wp

from world import CONE, D, Light, Solid, W

wp.config.quiet = True
wp.init()
wp.set_module_options({"enable_backward": False})
CARD = "cuda:0" if wp.is_cuda_available() else "cpu"
CIRCUITS = 21
Each = wp.types.vector(length=CIRCUITS, dtype=wp.float32)
UP = wp.constant(wp.vec3(0.0, 1.0, 0.0))
C0, C1 = wp.constant(CONE[0]), wp.constant(CONE[1])
TW, TD = wp.constant(W), wp.constant(D)
PI = wp.constant(math.pi)
REACH = wp.constant(0.09)
"""How far light gets in snow before it is eaten, metres."""


@wp.struct
class Tree:
    """Nodes in depth-first order: `skip` is where to go on when a node has been dealt with whole."""
    count: int
    at: wp.array(dtype=wp.vec3)
    much: wp.array(dtype=wp.vec4)
    """rgb electric, w sodium."""
    wide: wp.array(dtype=float)
    size: wp.array(dtype=float)
    gap: wp.array(dtype=float)
    """How far before the light a shadow ray stops, so that its own socket, glass or snow does not hide it."""
    skip: wp.array(dtype=int)
    circuit: wp.array(dtype=int)
    first: wp.array(dtype=int)
    last: wp.array(dtype=int)
    leaf: wp.array(dtype=int)
    sum: wp.array(dtype=float)
    ratio: float
    small: float
    """Below this share of the light there could be, only some of the rays are shot."""


@wp.struct
class Got:
    light: wp.vec4
    toward: wp.vec3
    all: float
    toward_s: wp.vec3
    all_s: float
    each: Each


@wp.struct
class Hit:
    face: int
    t: float
    at: wp.vec3
    normal: wp.vec3
    back: int


def tree(lights: list[Light], ratio: float = 0.08, gap: float = 0.03, small: float = 0.01) -> Tree:
    """ratio: how wide a branch may look (over its distance) and still stand for its bulbs."""
    at = np.array([one.at for one in lights], np.float64).reshape(-1, 3)
    much = np.zeros((len(lights), 4))
    for i, one in enumerate(lights):
        out = 1 - 0.5 * one.buried
        if one.kind == "sodium":
            much[i, 3] = one.rgb.max() * out
        else:
            much[i, :3] = one.rgb * out
    # A lamp shines through its shade: the whole of it is the source, not the bulb.
    size = np.array([max(one.size, 0.06) if one.kind == "table" else one.size for one in lights])
    gaps = np.array([gap + one.size + 0.15 * one.buried for one in lights])
    circuits = np.array([one.circuit for one in lights], int)
    weight = much @ np.array([0.2126, 0.7152, 0.0722, 0.3985]) + 1e-12
    cols: dict[str, list] = {k: [] for k in ("at", "much", "wide", "size", "gap", "skip", "circuit", "first", "last")}
    leaves: list[int] = []
    order: list[int] = []

    def grow(ids: np.ndarray) -> None:
        me = len(cols["at"])
        w = weight[ids]
        mid = (at[ids] * w[:, None]).sum(0) / w.sum()
        first = len(leaves)
        one = len(ids) == 1
        for k, v in (("at", mid), ("much", much[ids].sum(0)), ("wide", 0.0 if one else float(np.linalg.norm(at[ids] - mid, axis=1).max())), ("size", size[ids[0]] if one else 0.0),
                     ("gap", gaps[ids].max()), ("skip", 0), ("circuit", circuits[ids[0]]), ("first", first), ("last", 0)):
            cols[k].append(v)
        if one:
            leaves.append(me)
            order.append(int(ids[0]))
        else:
            span = np.ptp(at[ids], axis=0)
            along = ids[np.argsort(at[ids, int(np.argmax(span))], kind="stable")]
            grow(along[: len(ids) // 2])
            grow(along[len(ids) // 2 :])
        cols["skip"][me], cols["last"][me] = len(cols["at"]), len(leaves)

    # A circuit with sodium in it is one lamp each; lamps with a cone must stay leaves of their own.
    for c in np.unique(circuits):
        ids = np.flatnonzero(circuits == c)
        lamp = much[ids, 3] > 0
        for one in ids[lamp]:
            grow(np.array([one]))
        if (~lamp).any():
            grow(ids[~lamp])
    t = Tree()
    t.count = len(cols["at"])
    t.ratio, t.small = ratio, small
    arr = lambda v, k: wp.array(np.asarray(v), dtype=k, device=CARD)
    t.at, t.much = arr(np.array(cols["at"], np.float32).reshape(-1, 3), wp.vec3), arr(np.array(cols["much"], np.float32).reshape(-1, 4), wp.vec4)
    for k in ("wide", "size", "gap"):
        setattr(t, k, arr(np.array(cols[k], np.float32), float))
    for k in ("skip", "circuit", "first", "last"):
        setattr(t, k, arr(np.array(cols[k], np.int32), int))
    t.leaf = arr(np.array(leaves, np.int32), int)
    t.sum = arr(np.r_[0, np.cumsum(weight[order])].astype(np.float32), float)
    return t


def mesh(s: Solid) -> wp.Mesh:
    return wp.Mesh(points=wp.array(s.pos, dtype=wp.vec3, device=CARD), indices=wp.array(s.index.ravel(), dtype=int, device=CARD), bvh_constructor="sah", bvh_leaf_size=2)


@wp.func
def leave(o: wp.vec3, d: wp.vec3) -> float:
    """How far along the way the tile ends."""
    tx, tz = 1.0e9, 1.0e9
    if wp.abs(d[0]) > 1.0e-7:
        tx = (wp.sign(d[0]) * TW * 0.5 - o[0]) / d[0]
    if wp.abs(d[2]) > 1.0e-7:
        tz = (wp.sign(d[2]) * TD * 0.5 - o[2]) / d[2]
    return wp.max(wp.min(tx, tz), 0.0)


@wp.func
def home(p: wp.vec3) -> wp.vec3:
    return wp.vec3(p[0] - TW * wp.floor(p[0] / TW + 0.5), p[1], p[2] - TD * wp.floor(p[2] / TD + 0.5))


@wp.func
def blocked(id: wp.uint64, start: wp.vec3, d: wp.vec3, far: float) -> bool:
    o = home(start)
    rest = float(far)
    for _ in range(4):
        t = leave(o, d)
        if wp.mesh_query_ray_anyhit(id, o, d, wp.min(rest, t)):
            return True
        rest -= t
        if rest <= 0.0:
            return False
        o = home(o + d * (t + 1.0e-3))
    return False


@wp.func
def look(id: wp.uint64, start: wp.vec3, d: wp.vec3, far: float) -> Hit:
    h = Hit()
    h.face = -1
    o = home(start)
    rest, run = float(far), wp.float32(0.0)
    for _ in range(4):
        t = leave(o, d)
        q = wp.mesh_query_ray(id, o, d, wp.min(rest, t))
        if q.result:
            h.face = q.face
            h.t = run + q.t
            h.at = o + d * q.t
            h.normal = q.normal
            if wp.dot(q.normal, d) > 0.0:
                h.normal = -q.normal
                h.back = 1
            return h
        rest -= t
        run += t
        if rest <= 0.0:
            return h
        o = home(o + d * (t + 1.0e-3))
    return h


@wp.func
def ball(a: float, b: float) -> wp.vec3:
    z = 1.0 - 2.0 * a
    r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    return wp.vec3(r * wp.cos(2.0 * PI * b), z, r * wp.sin(2.0 * PI * b))


@wp.func
def over(n: wp.vec3, a: float, b: float) -> wp.vec3:
    """A way out of a surface, as often as light from there counts."""
    return wp.normalize(n * 1.0001 + ball(a, b))


@wp.func
def member(t: Tree, i: int, u: float) -> int:
    """One bulb of a branch, the brighter the likelier."""
    lo, hi = int(t.first[i]), int(t.last[i])
    want = t.sum[lo] + u * (t.sum[hi] - t.sum[lo])
    hi -= 1
    while lo < hi:
        m = (lo + hi) / 2
        if t.sum[m + 1] < want:
            lo = m + 1
        else:
            hi = m
    return t.leaf[lo]


@wp.func
def shift(v: wp.vec3) -> wp.vec3:
    """To the nearest copy."""
    return wp.vec3(v[0] - TW * wp.floor(v[0] / TW + 0.5), v[1], v[2] - TD * wp.floor(v[2] / TD + 0.5))


@wp.func
def brightest(w: wp.vec4) -> float:
    return wp.max(wp.max(w[0], w[1]), wp.max(w[2], w[3]))


@wp.func
def facing(sodium: float, d: wp.vec3, n: wp.vec3, flat: float) -> float:
    face = 1.0 + flat * (wp.dot(n, d) - 1.0)
    if sodium > 0.0:
        s = wp.clamp((d[1] - C0) / C1, 0.0, 1.0)
        face *= s * s * (3.0 - 2.0 * s)
    return wp.max(face, 0.0)


@wp.func
def least(t: Tree, p: wp.vec3, n: wp.vec3, flat: float, soft: float) -> float:
    """What counts as faint at p: a share of what there would be without any shade."""
    could = wp.float32(0.0)
    i = wp.int32(0)
    while i < t.count:
        v = shift(t.at[i] - p)
        far = wp.length(v)
        if t.skip[i] != i + 1 and t.wide[i] > 2.0 * t.ratio * far:
            i += 1
            continue
        could += brightest(t.much[i]) * facing(t.much[i][3], v / wp.max(far, 1.0e-4), n, flat) / (4.0 * PI * wp.max(far * far, soft + t.size[i] * t.size[i]))
        i = int(t.skip[i])
    return wp.max(could * t.small, 1.0e-9)


@wp.func
def direct(id: wp.uint64, t: Tree, p: wp.vec3, n: wp.vec3, flat: float, soft: float, lift: float, seed: wp.uint32) -> Got:
    return straight(id, t, p, n, flat, soft, lift, least(t, p, n, flat, soft), seed)


@wp.func
def straight(id: wp.uint64, t: Tree, p: wp.vec3, n: wp.vec3, flat: float, soft: float, lift: float, faint: float, seed: wp.uint32) -> Got:
    """Straight light at p. flat 1: on a surface facing n; 0: through the point from all round. soft: square of how near a light can count as being. Every light brighter than `faint`
    gets a ray; of the others one in so many, which counts for the rest. They are taken in turn as they add up, not by lot: neighbours in the tree are neighbours in space, so the choice is even."""
    g = Got()
    rng = wp.uint32(seed)
    due = wp.randf(rng)
    i = wp.int32(0)
    while i < t.count:
        v = shift(t.at[i] - p)
        far = wp.length(v)
        leaf = t.skip[i] == i + 1
        if not leaf and t.wide[i] > t.ratio * far:
            i += 1
            continue
        k = int(i)
        node = int(i)
        if not leaf:
            k = member(t, i, wp.randf(rng))
            v = shift(t.at[k] - p)
        far = wp.max(wp.length(v), 1.0e-4)
        much = t.much[i]
        circuit = wp.int32(t.circuit[i])
        i = wp.int32(t.skip[i])
        nearest = soft + t.size[k] * t.size[k]
        face = facing(much[3], v / far, n, flat)
        most = brightest(much) * face / (4.0 * PI * wp.max(far * far, nearest))
        # What gives much of the light here gets many rays, spread over the lamp, or its half shadows come out as specks.
        shots = wp.clamp(wp.int32(most / faint * t.small * 24.0), wp.where(t.small < 0.001 and (t.size[k] > 0.015 or not leaf), 7, 1), 12)
        gain = wp.float32(1.0)
        if most < faint:
            due += wp.max(most, 0.0) / faint
            if due < 1.0:
                continue
            due -= 1.0
            gain = faint / most
        turn = wp.randf(rng)
        sum, way, way_s = wp.vec4(), wp.vec3(), wp.vec3()
        all, all_s, fallen = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
        through = wp.int32(0)
        shot = wp.int32(0)
        many = int(shots)
        while shot < many:
            if not leaf and shot > 0:  # each ray to another of the branch's lights: a string half hidden by a door frame is half as bright, not here all and there none of it
                k = member(t, node, wp.randf(rng))
                v = shift(t.at[k] - p)
            to = v + ball((wp.float32(shot % shots) + wp.randf(rng)) / wp.float32(shots), turn + wp.float32(shot) * 0.618034) * t.size[k]
            shot += 1
            away = wp.max(wp.length(to), 1.0e-4)
            d = to / away
            face = facing(much[3], d, n, flat)
            end = away - t.gap[k]
            if face > 0.0 and not (end > lift and blocked(id, p + d * lift, d, end - lift)):
                through += 1
                w = much / (4.0 * PI * wp.max(away * away, nearest))
                sum += w * face
                lum = 0.2126 * w[0] + 0.7152 * w[1] + 0.0722 * w[2]
                way += d * lum
                all += lum
                way_s += d * w[3]
                all_s += w[3]
                fallen += (lum + 0.3985 * w[3]) * face
            # Seen in part: a dozen rays cannot say how large a part, and a wall in half shade comes out as sand. There, and only there, five times as many.
            if shot == shots and many == shots and shots >= 7 and t.small < 0.001 and through > 0 and through < shots:
                many = shots * 6
        gain = gain / wp.float32(many)
        g.light += sum * gain
        g.toward += way * gain
        g.all += all * gain
        g.toward_s += way_s * gain
        g.all_s += all_s * gain
        g.each[circuit] += fallen * gain
    return g


@wp.func
def from_snow(p: wp.vec3, n: wp.vec3, at: wp.array(dtype=wp.vec3), much: wp.array(dtype=wp.vec3), soft: float) -> wp.vec3:
    """Light coming out of snow from the bulbs it covers. As through_snow in air.py."""
    sum = wp.vec3()
    for i in range(at.shape[0]):
        v = p - at[i]
        r = wp.max(wp.sqrt(wp.dot(v, v) + soft * soft), 0.022)
        if r < 0.7:
            z = wp.max(wp.dot(v, n), 0.02)
            sum += much[i] * (z / (2.0 * PI * r * r * r) * (1.0 + r / REACH) * wp.exp(-r / REACH))
    return sum


def together(at: np.ndarray, way: np.ndarray) -> np.ndarray:
    """An order in which neighbours in space, facing alike, follow one another: the card runs them side by side, and rays that go the same way go much faster."""
    q = np.floor((at - at.min(0)) / 0.15).astype(np.uint64)
    key = np.zeros(len(at), np.uint64)
    for bit in range(9):
        for k in range(3):
            key |= ((q[:, k] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + k)
    side = np.abs(way).argmax(1)
    face = (side * 2 + (np.take_along_axis(way, side[:, None], 1)[:, 0] > 0)).astype(np.uint64)
    # Cells of 1.2 m, then the way they face, then the finer place.
    return np.argsort((key >> np.uint64(9) << np.uint64(12)) | (face << np.uint64(9)) | (key & np.uint64(511)), kind="stable")
