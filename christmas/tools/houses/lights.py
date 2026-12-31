"""Strings of old bulbs, hung by people: clips a hand's width off, a cord that sags, a green one where a red one died, and an end where the string ran out."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from shell import BLACK, WHITE, House, Tint, hue, rimmed
from wreaths import husk

FACTORY = ("red", "blue", "green", "orange", "amber")
GREEN_WIRE, WHITE_WIRE = hue("#0d1a10", "plastic"), hue("#c9c5b8", "plastic")
ORANGE_CORD = hue("#9c5524", "plastic")
REACH = {"c9": 0.042, "c7": 0.036, "mini": 0.018, "icicle": 0.018}
"""From the cord to where the glass begins"""
EAVE = 0.46
"""Between bulbs along gutters and gables: far enough for each to have a patch of its own"""


def pick(rng: np.random.Generator, colors: Sequence[str], k: int, wrong: float, dead: float) -> tuple[str, bool]:
    """The k-th bulb of a string: as it came from the factory, or what was in the box when that one died."""
    c = colors[k % len(colors)]
    if rng.random() < wrong:
        c = str(rng.choice([v for v in (*dict.fromkeys(colors), "white") if v != c] if len(set(colors)) > 1 else [c]))
    return c, bool(rng.random() < dead)


def socket(h: House, at: np.ndarray, way: np.ndarray, kind: str, tint: Tint, wire: np.ndarray | None = None) -> None:
    """What a bulb sits in. wire: the way the cord runs through its foot."""
    if kind in ("mini", "icicle"):
        husk(h.m, at, way, None, tint, 0.02, 4)
        return
    far = h.m.world(at)[2] > 3.4
    r, long = (0.0162, REACH[kind] + 0.003) if kind == "c9" else (0.0135, REACH[kind] + 0.003)
    h.m.tube([at - way * 0.013, at - way * 0.009, at + way * long], [r * 0.42, r * 0.78, r * 1.03], "plastic", 5 if far else 7, tint, caps=False)
    if wire is not None and not far and np.linalg.norm(wire) > 1e-6:  # its foot is pressed on over the cord
        w = wire / np.linalg.norm(wire) * r * 1.25
        h.m.tube([at - w, at + w], 0.0074, "plastic", 4, tint, caps=False)


def hold(h: House, p: np.ndarray, tint: Tint) -> None:
    """Something has to keep a cord where it is; what that is shows only when the house stands (`fasten`)."""
    if not hasattr(h, "clips"):
        h.clips = []  # type: ignore[attr-defined]
    h.clips.append((h.m.world(p), tint))  # type: ignore[attr-defined]


def fasten(h: House, reach: float = 0.3) -> None:
    """Clips from every cord to the nearest thing that can bear one: gutter, board, wall, rail. Last thing to do for a house; says where there is nothing."""
    clips = getattr(h, "clips", [])
    if not h.fine or not clips:
        return
    m, v = h.m, np.vstack(h.m.verts)
    hard = [f for f, q in zip(m.faces, m.mats, strict=True) if q in HARD]
    tree = BVHTree.FromPolygons(v.tolist(), hard)
    lost = []
    m.frames.append(np.eye(4))
    for p, tint in clips:
        near = tree.find_nearest(Vector(p))
        if (near[0] is None or near[3] > reach) and p[2] < 0.35:  # by a flower bed: a stake of its own in the snow
            m.tube([p - (0, 0, 0.004), p - (0, 0, 0.05), (p[0], p[1], -0.25)], [0.008, 0.0045, 0.0035], "plastic", 6, GREEN_WIRE)
            continue
        if near[0] is None or near[3] > reach:
            lost.append((round(near[3] or 9, 2), p.round(2).tolist()))
            continue
        q = np.array(near[0])
        if near[3] < 0.011:
            continue
        out = (p - q) / near[3]
        side = np.cross(out, (0, 0, 1.0)) if abs(out[2]) < 0.9 else np.array([1.0, 0, 0])
        side /= np.linalg.norm(side)
        if p[2] > 3.4:
            m.tube([q - out * 0.002, p - out * 0.004], [0.0045, 0.0028], "plastic", 3, tint, caps=False)
            continue
        # A strip of clear-grey plastic that grips the edge and ends in a loop round the cord.
        sag = np.array([0, 0, -0.12 * near[3]])
        loop = [p + 0.0085 * (math.cos(a) * -out + math.sin(a) * np.cross(side, out)) for a in np.linspace(0.3, 4.9, 4)]
        m.tube([q - out * 0.002, (p + q) / 2 + sag, *loop], [0.0055, 0.0027, *([0.0024] * 4)], "plastic", 3, tint, caps=False)
    m.frames.pop()
    if lost:
        print(f"  {len(lost)} CLIPS WITH NOTHING TO HOLD THEM, e.g. {max(lost)}", flush=True)


HARD = ("trim", "siding", "siding_wide", "brick", "brick_old", "brick_tan", "metal", "concrete", "shingle", "planks", "paint", "wood_raw")
CLIP = hue("#a9aaa4", "plastic")


def string(h: House, path: Sequence[Sequence[float]], kind: str = "c9", space: float = 0.305, colors: Sequence[str] = FACTORY, neat: float = 0.4, sets: int | None = None, count: int | None = None, blink: int = 0, wrong: float = 0.12,
           dead: float = 0.03, tail: float = 0.35, way: Sequence[float] = (0, 0, -1), clip: float = 0.0, tag: str = "", wire: Tint = GREEN_WIRE, slump: float = 0.2, only: Sequence[int] = (), lead: bool = False, per: int = 25, wound: bool = False, whole: bool = False) -> None:
    """Bulbs along a path. neat: 0 a child hung them, 1 a man with a level. sets: how many strings of `per` there were; the path beyond stays bare.
    only: numbers of sets that blink. way: where bulbs would point if everyone behaved. lead: a plug and cord hang from the first bulb too.
    wound: it holds by itself, and needs no clips. whole: its cord goes on past the last bulb to the end of the path, where another begins."""
    if not h.fine:
        return
    rng = h.rand(f"string{tag}{path[0][0]:.2f}{path[0][2]:.2f}")
    p = np.asarray(path, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = lambda s: np.array([np.interp(s, run, p[:, k]) for k in range(3)])
    messy = 1 - neat
    n = int(run[-1] / space)
    if sets:
        n = min(n, sets * per)
    if count:
        n = min(n, count)
    # Clips: between them the cord hangs through.
    clips, s, clip = [0.0], 0.0, clip or max(0.62, space * 2)
    while s < run[-1]:
        s += clip * (1 + rng.uniform(-0.35, 0.35) * messy) * (2 if rng.random() < 0.12 * messy else 1)
        clips.append(min(s, run[-1]))
    clips = np.array(clips)
    off = rng.normal(0, 0.016 * messy, len(clips))
    off[[0, -1]] = 0  # where others join on
    deep = rng.uniform(0.4, 1.0, len(clips)) * messy * slump

    def cord(s: float) -> np.ndarray:
        k = min(max(int(np.searchsorted(clips, s, "right")) - 1, 0), len(clips) - 2)
        gap = max(clips[k + 1] - clips[k], 1e-6)
        t = min(max((s - clips[k]) / gap, 0), 1)
        q = at(s)
        low = off[k] * (1 - t) + off[k + 1] * t - deep[k] * (gap / 0.62) ** 1.5 * t * (1 - t)
        steep = abs((at(min(s + 0.05, run[-1])) - at(max(s - 0.05, 0)))[2]) / 0.1
        return q + np.array([low * 0.6 * steep, 0, low * (1 - min(steep, 1) * 0.6)])

    want = np.asarray(way, float) / np.linalg.norm(way)
    pts: list[np.ndarray] = []
    sid = 0
    mini = kind == "mini"
    for k in range(n):
        if k % per == 0:
            sid = h.next_string()
        s = (k + 0.5) * space + rng.normal(0, 0.03 * messy)
        q = cord(s)
        tilt = rng.normal(0, 0.03 + 0.34 * messy, 3)
        if rng.random() < 0.13 * messy:  # turned some other way altogether
            tilt = tilt + rng.normal(0, 0.8, 3)
        d = want + tilt
        d[1] = min(d[1], 0.25)
        d /= np.linalg.norm(d)
        c, off_ = pick(rng, colors, k, wrong, dead)
        socket(h, q, d, kind, wire, cord(min(s + 0.03, run[-1])) - cord(max(s - 0.03, 0)))
        h.a.bulb(kind, c, q + d * REACH[kind], d, sid, off_, blink if not only or k // per in only else 0, clear=mini)
        if pts and mini and wound and space < 0.08 and tag.startswith("spiral"):  # round the bar, not across it
            pts += [cord(s - space * 2 / 3), cord(s - space / 3)]
        if pts and not mini:
            pts.append(cord(s - space / 2) - (0, 0, 0.012 * messy + 0.002))
        pts.append(q)
    if not pts:
        return
    if not wound:
        for c in clips[clips <= (run[-1] if whole else (n - 0.5) * space)]:  # none where there is no cord
            hold(h, cord(float(c)), CLIP)
    if clips[0] < 0.5 * space and len(pts) > 1:  # it begins at its first clip, not at its first bulb
        pts.insert(0, cord(0.0))
    if whole or wound:
        pts.append(cord(run[-1]))
    if tail:
        e = pts[-1]
        side = (at(run[-1]) - at(max(run[-1] - 0.2, 0)))
        side = side / max(np.linalg.norm(side), 1e-6)
        pts += [e + side * 0.05 - (0, 0, tail * 0.4), e + side * 0.03 - (0, 0.004, tail * 0.8), e + side * 0.07 - (0, 0.01, tail)]
        h.m.box(tuple(pts[-1] - (0.009, 0.007, 0.035)), tuple(pts[-1] + (0.009, 0.007, 0.004)), "plastic", wire)
    if lead:
        s = pts[0]
        pts = [s - (0.02, 0, 0.4), s - (0.04, 0, 0.2), *pts]
    h.m.tube(pts, 0.0024 if mini else 0.0044, "plastic", 3 if mini else 4, wire, caps=False)


def fallen(h: House, path: Sequence[Sequence[float]], kind: str = "c9", space: float = 0.42, colors: Sequence[str] = FACTORY, tag: str = "", buried: float = 0.0, **more: object) -> None:
    """The part of a string that has come off and hangs or lies as it fell: the path is where the cord runs, bulbs dangle from it anyhow."""
    if not h.fine:
        return
    rng = h.rand("fallen" + tag)
    p = np.asarray(path, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    sid, pts = h.next_string(), []
    for k in range(int(run[-1] / space) + 1):
        s = min(k * space, run[-1])
        q = np.array([np.interp(s, run, p[:, j]) for j in range(3)])
        ahead = np.array([np.interp(min(s + 0.1, run[-1]), run, p[:, j]) for j in range(3)]) - q
        d = rng.normal(0, 0.5, 3) + (0, -0.5, -0.3) + ahead * 2
        d /= np.linalg.norm(d)
        c, off = pick(rng, colors, k, 0.12, 0.04)
        socket(h, q, d, kind, GREEN_WIRE)
        low = q[2] < 0.05
        h.a.bulb(kind, c, q + d * REACH[kind], d, sid, off, 0, float(rng.uniform(0.2, 0.9)) if low else buried, **more)  # type: ignore[arg-type]
        if pts:
            pts.append((pts[-1] + q) / 2 + rng.normal(0, 0.012, 3))
        pts.append(q)
    h.m.tube(pts, 0.0044, "plastic", 3, GREEN_WIRE, caps=False)


def icicle_lights(h: House, path: Sequence[Sequence[float]], every: float = 0.19, dead: Sequence[tuple[float, float]] = (), tag: str = "", tail: float = 0.3, longest: int = 5) -> None:
    """White cord along the eave with drops of three to seven minis, tangled a little. dead: stretches (metres along) that have gone out."""
    if not h.fine:
        return
    rng = h.rand("icicle" + tag)
    p = np.asarray(path, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = lambda s: np.array([np.interp(s, run, p[:, k]) for k in range(3)])
    lengths = (3, 5, 2, 4, 3, 5, 1, 4)
    top, s, k, sid, used = [], 0.05, 0, h.next_string(), 0
    while s < run[-1]:
        q = at(s) - (0, 0, 0.016 * abs(math.sin(s * 5.2)))
        top.append(q)
        n = min(lengths[k % len(lengths)], longest)
        off = any(a <= s <= b for a, b in dead)
        line, c = [q], q.copy()
        curl = rng.normal(0, 0.012, 2)
        for _ in range(n):
            c = c + (curl[0] + rng.normal(0, 0.009), min(curl[1], 0.004) + rng.normal(0, 0.004), -rng.uniform(0.055, 0.085))
            line.append(c.copy())
            d = np.array([rng.normal(0, 0.5), rng.normal(-0.2, 0.3), -1.0])
            d /= np.linalg.norm(d)
            h.a.bulb("icicle", "white", c, d, sid, off or bool(rng.random() < 0.015), clear=True)
            used += 1
        if used > 100:
            sid, used = h.next_string(), 0
        h.m.tube(line, 0.0021, "plastic", 3, WHITE_WIRE, caps=False)
        s += every * rng.uniform(0.75, 1.25)
        k += 1
    for q in np.arange(0.03, run[-1], 0.62):
        hold(h, at(float(q)) - (0, 0, 0.016 * abs(math.sin(q * 5.2))), WHITE_WIRE)
    top = [at(0.0), *top, at(run[-1])]
    if tail:
        top += [top[-1] - (0, 0, tail * 0.5), top[-1] - (0.03, 0, tail)]
    h.m.tube(top, 0.003, "plastic", 3, WHITE_WIRE, caps=False)


def spiral(h: House, a: Sequence[float], b: Sequence[float], r: float, pitch: float = 0.15, kind: str = "mini", space: float = 0.09, colors: Sequence[str] = ("white",), tag: str = "", dead: float = 0.02) -> None:
    """Wound round a rail or a post."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    long = float(np.linalg.norm(b - a))
    d = (b - a) / long
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    n = max(8, round(long / pitch * 6))
    t = np.linspace(0, 1, n)
    f = t * max(1, round(long / pitch)) * 2 * math.pi  # whole turns: it ends on the side it began, where the next one takes over
    path = a + (b - a) * t[:, None] + r * (np.cos(f)[:, None] * u + np.sin(f)[:, None] * w)
    string(h, path, kind, space, colors, neat=0.75, dead=dead, wrong=0, tail=0, tag="spiral" + tag, per=50, slump=0, wound=True)


def cord(h: House, path: Sequence[Sequence[float]], tint: Tint = ORANGE_CORD, lie: float = 0.0) -> None:
    """An extension cord. lie: how far, in metres, it strays from the path where it lies in the snow: thrown out in loose bends, sinking under for a stretch and coming up again."""
    if not h.fine:
        return
    if lie:
        rng, p = h.rand("lie"), np.asarray(path, float)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.linspace(0, run[-1], round(run[-1] / 0.085))
        q = np.stack([np.interp(s, run, p[:, k]) for k in range(3)], -1)
        for _ in range(10):  # no corners in rubber
            q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        a, b, c = rng.uniform(0, 6.28, 3)
        down = np.clip((0.12 - q[:, 2]) / 0.1, 0, 1)
        q[:, 1] += down * lie * (np.sin(s * 1.5 + a) + 0.6 * np.sin(s * 3.4 + b))
        q[:, 0] += down * lie * 0.9 * np.sin(s * 2.3 + c)
        q[:, 2] += down * (0.017 * np.sin(s * 2.7 + b) + 0.008 * np.sin(s * 6.1 + a) - 0.004)
        path = q
    h.m.tube(path, 0.0045, "plastic", 3 if lie else 4, tint, caps=False)


def feed(h: House, path: Sequence[Sequence[float]], tint: Tint = GREEN_WIRE, r: float = 0.0042, plug: bool = False) -> None:
    """A lead from a string on to where the current comes from, stapled along wall and soffit; its corners are bends, not kinks. plug: it ends in one, 5 cm before the last point."""
    if not h.fine:
        return
    p = [np.asarray(q, float) for q in path]
    line = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):  # round every corner
        u, v = a - b, c - b
        k, j = np.linalg.norm(u), np.linalg.norm(v)
        t = min(0.03, 0.4 * k, 0.4 * j)
        q0, q1 = b + u / max(k, 1e-9) * t, b + v / max(j, 1e-9) * t
        line += [q0, (q0 + q1) / 4 + b / 2, q1]
    line.append(p[-1])
    h.m.tube(line, r, "plastic", 5, tint, caps=False)
    if plug:
        d = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2])
        h.m.tube([p[-1] - d * 0.03, p[-1] - d * 0.02, p[-1], p[-1] + d * 0.004], [r, 0.009, 0.0115, 0.0105], "plastic", 8, tint)
    for a, b in itertools.pairwise(p):  # staples
        far = float(np.linalg.norm(b - a))
        if far > 0.7 and abs(b[1] - a[1]) < 0.05:
            along = (b - a) / far
            side = np.cross(along, (0, 1.0, 0))
            for t in np.arange(0.35, far - 0.15, 0.7):
                q = a + along * t
                h.m.tube([q + side * 0.007 + (0, r + 0.004, 0), q + side * 0.006 - (0, r + 0.0012, 0), q - side * 0.006 - (0, r + 0.0012, 0), q - side * 0.007 + (0, r + 0.004, 0)], 0.0011, "metal", 3, hue("#9a9c9c", "metal"), caps=False)


def down(h: House, x: float, wall: float, z: float, tint: Tint = GREEN_WIRE, out: bool = False) -> list[tuple[float, float, float]]:
    """An outlet at x, z on the wall at y = wall, and the last points of a lead that comes down to it. out: somebody has pulled the plug: it hangs beside the box."""
    if h.fine:
        with h.at((0, wall, 0)):
            outlet(h, x, z, not out)
    if out:
        return [(x + 0.1, wall - 0.006, z + 0.24), (x + 0.1, wall - 0.012, z + 0.05), (x + 0.106, wall - 0.022, z - 0.09)]
    return [(x, wall - 0.006, z + 0.22), (x, wall - 0.05, z + 0.12), (x + 0.03, wall - 0.13, z + 0.045), (x + 0.012, wall - 0.135, z - 0.02), (x, wall - 0.1, z - 0.005)]


def mains(h: House, start: Sequence[float], x: float, under: float, wall: float = 0.0, z: float = 0.5, step: tuple[float, float] | None = None, ledge: float | None = None, tint: Tint = GREEN_WIRE, out: bool = False) -> None:
    """From the end of a string on a gutter (start) along it to x, in under the soffit (`under` high), down the wall at y = wall and into an outlet at z. step: (height, y) where the wall below stands back;
    ledge: how high a course of bricks juts out that it has to go over. out: as in `down`."""
    if not h.fine:
        return
    a = np.asarray(start, float)
    y, w = wall - 0.03, x + (0.1 if out else 0)
    path = [a, *([(w, a[1], a[2] - 0.004)] if abs(w - a[0]) > 0.05 else []), (w, a[1] + 0.05, a[2] - 0.012), (w, a[1] + 0.2, under - 0.006), (w, y, under - 0.008), (w, y, under - 0.13), (w, wall - 0.006, under - 0.2)]
    if step:
        path += [(w, wall - 0.006, step[0] - 0.008), (w, step[1] - 0.006, step[0] - 0.008)]
        wall = step[1]
    if ledge:
        path += [(w, wall - 0.006, ledge + 0.06), (w, wall - 0.06, ledge + 0.02), (w, wall - 0.06, ledge - 0.09), (w, wall - 0.006, ledge - 0.13)]
    feed(h, [*path, *down(h, x, wall, z, tint, out)], tint, plug=out)


def outlet(h: House, x: float, z: float, used: bool = True) -> None:
    """The grey box by the door everything is plugged into, its lid held up by one adapter too many."""
    m = h.m
    if not h.fine:
        return
    grey = hue("#9b9c9a", "metal")
    m.bevel_box((x - 0.038, -0.034, z - 0.06), (x + 0.038, 0.004, z + 0.06), 0.006, "metal", grey)
    m.bevel_box((x - 0.045, -0.041, z - 0.067), (x + 0.045, -0.033, z + 0.067), 0.0035, "metal", (*(0.9 * c for c in grey[:3]), grey[3]))
    m.tube([(x - 0.036, -0.042, z + 0.058), (x + 0.036, -0.042, z + 0.058)], 0.0045, "metal", 8, grey)
    for q in (-0.05, 0.05):  # its screws
        with h.at((x, -0.041, z + q * 1.12), 0, 90):
            m.lathe([(0.0042, 0), (0.0036, 0.0016), (0, 0.002)], "metal", 8, tint=hue("#c8c8c4", "metal"))
    with h.at((x, -0.043, z + 0.058), 0, -62 if used else -6):  # the lid, a spring behind it
        m.bevel_box((-0.036, -0.004, -0.106), (0.036, 0.0, 0.002), 0.0018, "metal", grey)
    if used:
        m.bevel_box((x - 0.027, -0.082, z - 0.043), (x + 0.027, -0.04, z + 0.026), 0.006, "plastic", ORANGE_CORD)
        m.bevel_box((x - 0.017, -0.112, z - 0.022), (x + 0.017, -0.081, z + 0.008), 0.006, "plastic", GREEN_WIRE)
    else:
        for q in (0.026, -0.022):
            m.box((x - 0.0165, -0.0415, z + q - 0.014), (x + 0.0165, -0.036, z + q + 0.014), "plastic", hue("#8a7a66", "plastic"), skip="k")


def lantern(h: House, x: float, z: float, y: float = 0.0, tall: float = 0.36, tint: Tint | None = None, much: float = 0.8, snow: bool = True, hang: bool = False, clear: bool = True) -> None:
    """A coach lantern on the wall (or hanging from its top at z), one frosted 60 W bulb in it. much 0: off."""
    m, t = h.m, tint or hue("#a8772c", "metal")
    c = y - 0.13 if not hang else y
    s = tall / 0.36
    base = z - 0.12 * s
    if not h.fine:  # from the street: a hood, a glow, a foot
        m.lathe([(0.1 * s, 0.2 * s), (0.03 * s, 0.28 * s)], "metal", 4, (x, c, base), t)
        m.lathe([(0.055 * s, -0.02 * s), (0.055 * s, 0.01)], "metal", 4, (x, c, base), t)
        glow = (1.0, 0.5, 0.17, min(1.0, 1.1 * much)) if much > 0 else (0.2, 0.2, 0.18, 0.0)
        m.lathe([(0.015, 0.015), (0.032, 0.07), (0.0, 0.11)], "lit" if much > 0 else "plastic", 4, (x, c, base), glow)
        return
    glow = (1.0, 0.5, 0.17, min(1.0, 1.1 * much)) if much > 0 else (0.2, 0.2, 0.18, 0.0)
    from fittings import coach

    coach(h, x, z, y, s, t, glow, much > 0, hang)
    if not hang:
        h.a.solid_box(x - 0.08 * s, c - 0.03, x + 0.08 * s, y)  # at the height of a face
    if much > 0:
        # In front of the glass bulb, not inside it, where it would be shut in.
        h.a.lamp("porch", (x, c - 0.045, base + 0.1 * s), much * 0.55, (1, 0.42, 0.10), 0.05)
        # Its panes are old and dusty and glow as a whole: that fills the shade its own hood and foot would throw on the wall, which is black only round a bare point of light.
        for side in (-1, 1):
            h.a.lamp("porch", (x + side * 0.12 * s, c - 0.12, base + 0.11 * s), much * 0.225, (1, 0.42, 0.10), 0.07)
    if snow and not hang:
        first = len(m.faces)
        m.lathe([(0.1075 * s, -0.034 * s), (0.114 * s, -0.012 * s), (0.09 * s, 0.022 * s), (0.058 * s, 0.046 * s), (0.03 * s, 0.059 * s), (0.014 * s, 0.062 * s)], "snow", 18, (x, c, base + 0.24 * s))
        rimmed(m, first)


__all__ = ["BLACK", "EAVE", "FACTORY", "GREEN_WIRE", "ORANGE_CORD", "REACH", "WHITE", "WHITE_WIRE", "cord", "down", "fallen", "fasten", "feed", "icicle_lights", "lantern", "mains", "outlet", "pick", "socket", "spiral", "string"]
