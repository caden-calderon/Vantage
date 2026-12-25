"""Strings of old bulbs, hung by people: clips a hand's width off, a cord that sags, a green one where a red one died, and an end where the string ran out."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from shell import BLACK, WHITE, House, Tint, hue, rimmed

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


def socket(h: House, at: np.ndarray, way: np.ndarray, kind: str, tint: Tint) -> None:
    if kind in ("mini", "icicle"):
        h.m.tube([at - way * 0.004, at + way * 0.02], [0.0036, 0.0030], "plastic", 3, tint, caps=False)
    else:
        r = 0.0162 if kind == "c9" else 0.0135
        h.m.tube([at - way * 0.012, at + way * (REACH[kind] + 0.003)], [r * 0.78, r * 1.04], "plastic", 5, tint, caps=False)


def string(h: House, path: Sequence[Sequence[float]], kind: str = "c9", space: float = 0.305, colors: Sequence[str] = FACTORY, neat: float = 0.4, sets: int | None = None, count: int | None = None, blink: int = 0, wrong: float = 0.12,
           dead: float = 0.03, tail: float = 0.35, way: Sequence[float] = (0, 0, -1), clip: float = 0.0, tag: str = "", wire: Tint = GREEN_WIRE, slump: float = 0.2, only: Sequence[int] = (), lead: bool = False, per: int = 25) -> None:
    """Bulbs along a path. neat: 0 a child hung them, 1 a man with a level. sets: how many strings of `per` there were; the path beyond stays bare.
    only: numbers of sets that blink. way: where bulbs would point if everyone behaved. lead: a plug and cord hang from the first bulb too."""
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
        socket(h, q, d, kind, wire)
        h.a.bulb(kind, c, q + d * REACH[kind], d, sid, off_, blink if not only or k // per in only else 0, clear=mini)
        if pts and not mini:
            pts.append(cord(s - space / 2) - (0, 0, 0.012 * messy + 0.002))
        pts.append(q)
    if not pts:
        return
    if tail:
        e = pts[-1]
        side = (at(run[-1]) - at(max(run[-1] - 0.2, 0)))
        side = side / max(np.linalg.norm(side), 1e-6)
        pts += [e + side * 0.05 - (0, 0, tail * 0.4), e + side * 0.03 - (0, 0.004, tail * 0.8), e + side * 0.07 - (0, 0.01, tail)]
        h.m.box(tuple(pts[-1] - (0.009, 0.007, 0.035)), tuple(pts[-1] + (0.009, 0.007, 0.004)), "plastic", wire)
    if lead:
        s = pts[0]
        pts = [s - (0.02, 0, 0.4), s - (0.04, 0, 0.2), *pts]
    h.m.tube(pts, 0.0024 if mini else 0.0044, "plastic", 3, wire, caps=False)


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
    f = t * long / pitch * 2 * math.pi
    path = a + (b - a) * t[:, None] + r * (np.cos(f)[:, None] * u + np.sin(f)[:, None] * w)
    string(h, path, kind, space, colors, neat=0.75, dead=dead, wrong=0, tail=0, tag="spiral" + tag, per=50, slump=0)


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


def outlet(h: House, x: float, z: float) -> None:
    """The grey box by the door everything is plugged into, one adapter too many."""
    m = h.m
    if not h.fine:
        return
    m.box((x - 0.045, -0.035, z - 0.06), (x + 0.045, 0, z + 0.06), "metal", hue("#9b9c9a", "metal"), skip="k")
    m.box((x - 0.028, -0.075, z - 0.04), (x + 0.028, -0.035, z + 0.03), "plastic", ORANGE_CORD, skip="k")
    m.box((x - 0.02, -0.1, z - 0.02), (x + 0.02, -0.075, z + 0.01), "plastic", GREEN_WIRE, skip="k")


def lantern(h: House, x: float, z: float, y: float = 0.0, tall: float = 0.36, tint: Tint | None = None, much: float = 0.8, snow: bool = True, hang: bool = False, clear: bool = True) -> None:
    """A coach lantern on the wall (or hanging from its top at z), one frosted 60 W bulb in it. much 0: off."""
    m, t = h.m, tint or hue("#a8772c", "metal")
    n = 6 if h.fine else 4
    c = y - 0.13 if not hang else y
    s = tall / 0.36
    base = z - 0.12 * s
    if not h.fine:  # from the street: a hood, a glow, a foot
        m.lathe([(0.1 * s, 0.2 * s), (0.03 * s, 0.28 * s)], "metal", 4, (x, c, base), t)
        m.lathe([(0.055 * s, -0.02 * s), (0.055 * s, 0.01)], "metal", 4, (x, c, base), t)
        glow = (1.0, 0.5, 0.17, min(1.0, 1.1 * much)) if much > 0 else (0.2, 0.2, 0.18, 0.0)
        m.lathe([(0.015, 0.015), (0.032, 0.07), (0.0, 0.11)], "lit" if much > 0 else "plastic", 4, (x, c, base), glow)
        return
    if not hang:
        m.box((x - 0.045, y - 0.02, z - 0.12), (x + 0.045, y, z + 0.1), "metal", t, skip="k")
        m.tube([(x, y, z + 0.06), (x, y - 0.06, z + 0.13 * s), (x, c, z + 0.2 * s)], 0.01, "metal", 5 if h.fine else 3, t, caps=False)
    m.lathe([(0.0, 0.002), (0.085 * s, 0), (0.1 * s, 0.01), (0.03 * s, 0.075 * s), (0.012, 0.09 * s), (0.016, 0.105 * s), (0, 0.12 * s)], "metal", n, (x, c, base + 0.2 * s), t)
    m.lathe([(0, -0.045 * s), (0.014, -0.035 * s), (0.05 * s, -0.01 * s), (0.055 * s, 0), (0, 0.002)], "metal", n, (x, c, base), t)
    top, low = 0.083 * s, 0.053 * s
    a = np.arange(n) / n * 2 * math.pi
    if h.fine:
        for q in a:
            m.tube([(x + low * math.cos(q), c + low * math.sin(q), base), (x + top * math.cos(q), c + top * math.sin(q), base + 0.2 * s)], 0.005, "metal", 3, t, caps=False)
            r = q + 2 * math.pi / n
            h.a.pane.poly([(x + low * math.cos(q), c + low * math.sin(q), base), (x + low * math.cos(r), c + low * math.sin(r), base), (x + top * math.cos(r), c + top * math.sin(r), base + 0.2 * s), (x + top * math.cos(q), c + top * math.sin(q), base + 0.2 * s)], "glass_dark")
    glow = (1.0, 0.5, 0.17, min(1.0, 1.1 * much)) if much > 0 else (0.2, 0.2, 0.18, 0.0)
    m.lathe([(0.01, 0), (0.016, 0.02), (0.03, 0.055), (0.026, 0.08), (0, 0.098)], "lit" if much > 0 else "plastic", 12 if h.fine else 4, (x, c, base + 0.012), glow)
    if much > 0 and h.fine:
        # In front of the glass bulb, not inside it, where it would be shut in.
        h.a.lamp("porch", (x, c - 0.045, base + 0.1 * s), much * 0.55, (1, 0.42, 0.10), 0.05)
        # Its panes are old and dusty and glow as a whole: that fills the shade its own hood and foot would throw on the wall, which is black only round a bare point of light.
        for side in (-1, 1):
            h.a.lamp("porch", (x + side * 0.12 * s, c - 0.12, base + 0.11 * s), much * 0.225, (1, 0.42, 0.10), 0.07)
    if snow and h.fine and not hang:
        first = len(m.faces)
        m.lathe([(0.106 * s, -0.032 * s), (0.113 * s, -0.01), (0.085 * s, 0.03), (0.045 * s, 0.055), (0, 0.062)], "snow", 14, (x, c, base + 0.24 * s))
        rimmed(m, first)


__all__ = ["BLACK", "EAVE", "FACTORY", "GREEN_WIRE", "ORANGE_CORD", "REACH", "WHITE", "WHITE_WIRE", "cord", "fallen", "icicle_lights", "lantern", "outlet", "pick", "socket", "spiral", "string"]
