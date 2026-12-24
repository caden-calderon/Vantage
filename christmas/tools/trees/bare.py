"""Bare trees: maples, birches, snags, the little lit one. Main limbs leave the trunk where they are told to; every side branch then looks for the emptiest place around it
and goes there, as long as its limb has still to go. Limbs are as thick as what hangs on them asks, twigs come in pairs, and snow lies along the top of whatever is not too steep.

One skeleton gives all three levels: the thinner ones leave out points, sides and most twigs, and make the twigs they keep wider by as much.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from heap import (
    PALETTE,
    UP,
    Asset,
    Heap,
    bank,
    dome,
    quads,
    ribbon,
    sleeve,
    snow_at,
    streaks,
    tube,
    unit,
)


@dataclass
class Shape:
    seed: int
    height: float
    spread: float
    """Radius of the crown."""
    fork: float
    """Where the trunk parts into limbs."""
    trunk: float
    """Radius at breast height."""
    limbs: list[tuple[float, ...]] = field(default_factory=list)
    """(height on the trunk, way round in degrees, degrees above level, share of the way to the crown's edge, and if it is short, metres)"""
    low: float = 3.0
    """Lowest the crown comes."""
    step: float = 0.33
    leader: float = 0.75
    """How far up the trunk goes on as one."""
    lean: tuple[float, float] = (0, 0)
    rise: float = 0.22
    """How strongly young wood turns up."""
    pairs: bool = True
    twigs: int = 590
    dense: float = 1.0
    """Twigs for each metre of young branch, against a maple."""
    twig: float = 0.85
    droop: float = -0.25
    """What twigs do along their length: below 0 they turn up."""
    every: float = 0.95
    """Metres between side branches on a main limb."""
    bark: str = "bark_maple"
    snow: float = 1.0
    crown: float = 1.0
    """Below 1 the crown is widest low down, above 1 high up."""
    thick: float = 0.008
    """Radius of the outermost branches."""
    stems: list[tuple[float, float, float]] = field(default_factory=list)
    """More trunks from the same root: (way round, lean in metres at the top, height)."""
    broken: bool = False
    """The top has come off."""
    ground: tuple[float, float, float] = (0.0, 0.0, 1.0)
    """How the snow lies at its foot, see GROUND in heap.py."""
    scale: float = 1.0
    """Grown at this size, then made smaller, so that everything about it is finer."""


class Skeleton:
    def __init__(self, s: Shape) -> None:
        self.s, self.rng = s, np.random.default_rng(s.seed)
        self.pos: list[np.ndarray] = []
        self.up: list[int] = []

    def node(self, p: np.ndarray, parent: int) -> int:
        self.pos.append(np.asarray(p, float))
        self.up.append(parent)
        return len(self.pos) - 1

    def limb(self, i: int, d: np.ndarray, long: float, share: float, order: int) -> None:
        """One limb, and what grows from it. A side branch looks for the emptiest place around it, and is as long as the limb has still to go."""
        s, rng = self.s, self.rng
        p, last, bend, gone, side = self.pos[i], i, rng.uniform(0, 6.28, 2), 0.0, unit(np.cross(d, UP) + 1e-6)
        path = []
        while gone < long:
            k = gone / s.step
            # Out first, then a slow turn upward, with the elbows old wood has.
            d = unit(d + UP * s.rise * (0.2 if order == 1 else 0.3) + side * 0.09 * np.sin(k * 0.55 + bend[0]) + UP * 0.09 * np.sin(k * 0.47 + bend[1]) + rng.normal(0, 0.05, 3))
            p = p + d * s.step
            a = np.arctan2(p[1], p[0])
            edge = 1 + 0.10 * np.sin(a * 3 + s.seed) + 0.08 * np.sin(a * 5 + p[2] * 0.9 + s.seed * 2)
            wide = np.linalg.norm(p[:2] - np.array(s.lean) * p[2] / s.height) / s.spread
            if wide > share * edge or p[2] > s.height * 0.97 or p[2] > s.low + 2 and self.inside(p) > (share + 0.14) * edge:
                break
            last = self.node(p, last)
            path.append((last, d, gone))
            gone += s.step
        if order > 2 or not path:
            return
        at, every = (0.9, s.every) if order == 1 else (0.45, s.every * 0.72)
        for last, d, g in path:
            if g < at:
                continue
            at = g + every * rng.uniform(0.75, 1.3)
            left = (gone - g) * 0.62 + (0.9 if order == 1 else 0.4)
            pos = np.array(self.pos)
            best, most = None, -1.0
            across = unit(np.cross(d, UP) + 1e-6)
            for t in rng.uniform(0, 6.28, 7):
                o = across * np.cos(t) + np.cross(across, d) * np.sin(t)
                go = unit(d * rng.uniform(0.65, 1.0) + o * 0.8 + UP * 0.12)
                q = self.pos[last] + go * min(left, 1.7) * 0.8
                room = float(np.linalg.norm(pos - q, axis=1).min()) * (1.0 if go[2] > -0.05 else 0.6)
                if room > most:
                    best, most = go, room
            self.limb(last, best, left * rng.uniform(0.7, 1.1), 1.0, order + 1)

    def inside(self, p: np.ndarray) -> np.ndarray:
        """0 in the middle of the crown, 1 at its edge."""
        s = self.s
        mid, half = (s.height + s.low) / 2, (s.height - s.low) / 2
        t = np.clip((p[..., 2] - mid) / half, -1.5, 1.5)
        wide = s.spread * (1 + (s.crown - 1) * t * 0.5)
        c = np.array(s.lean) * np.clip(p[..., 2:3] / s.height, 0, 1)
        r = np.linalg.norm(p[..., :2] - c, axis=-1) / wide
        return np.sqrt(r**2 + np.abs(t) ** 2.4)

    def grow(self) -> None:
        s, rng = self.s, self.rng
        stems = [(0.0, 0.0, s.height * s.leader), *[(np.radians(a), b, c * s.leader) for a, b, c in s.stems]]
        for turn, away, top in stems:
            last, wobble = -1, rng.uniform(0, 6.28, 4)
            trunk = []
            for z in np.r_[-0.35, np.arange(0, top, s.step)]:
                k = max(z, 0) / s.height
                x = s.lean[0] * k**1.4 + np.cos(turn) * away * k**0.8 + 0.035 * s.height * k * np.sin(z * 0.75 + wobble[0])
                y = s.lean[1] * k**1.4 + np.sin(turn) * away * k**0.8 + 0.035 * s.height * k * np.sin(z * 0.62 + wobble[1])
                last = self.node((x + (0.07 * np.cos(turn) if away else 0), y + (0.07 * np.sin(turn) if away else 0), z), last)
                trunk.append(last)
            if turn == 0 and not away:
                first, self.stump = trunk, trunk[-1]
            if away:
                # Another stem from the same root, with side branches all the way up.
                for n, z in enumerate(np.arange(top * 0.34, top, 0.75)):
                    i = trunk[int(np.argmin([abs(self.pos[k][2] - z) for k in trunk]))]
                    a, e = turn + rng.normal(0, 0.9) + (n % 2) * 1.6, np.radians(rng.uniform(42, 60))
                    self.limb(i, np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), 30.0, 0.95, 2)
                self.limb(last, unit(self.pos[last] - self.pos[last - 2]), 30.0, 0.95, 2)
        for h, turn, rise, share, *short in s.limbs:
            i = first[int(np.argmin([abs(self.pos[k][2] - h) for k in first]))]
            a, e = np.radians(turn), np.radians(rise)
            self.limb(i, np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), short[0] if short else 30.0, share, 2 if short else 1)
        if s.limbs and not s.broken:
            # The trunk itself goes on as a limb.
            self.limb(first[-1], unit(self.pos[first[-1]] - self.pos[first[-3]]), 30.0, 0.9, 1)
        self.smooth()
        self.thicken()

    def smooth(self) -> None:
        pos, up = np.array(self.pos), np.array(self.up)
        kids = [[] for _ in pos]
        for i, k in enumerate(up):
            if k >= 0:
                kids[k].append(i)
        for _ in range(3):
            new = pos.copy()
            for i, k in enumerate(up):
                if k >= 0 and len(kids[i]) == 1 and pos[i][2] > 1:
                    new[i] = pos[i] * 0.4 + (pos[k] + pos[kids[i][0]]) * 0.3
            pos = new
        # Young wood has an elbow at every bud it ever grew from.
        bend = self.rng.normal(0, 0.03, pos.shape) * (pos[:, 2:] > 1.5)
        for i, k in enumerate(up if self.s.scale == 1 else ()):  # The little one has its lights where they were hung.
            if k >= 0 and self.near_tip(i, kids) < 5:
                pos[i] += bend[i]
        self.p, self.parent, self.kids = pos, up, kids

    @staticmethod
    def near_tip(i: int, kids: list[list[int]]) -> int:
        """Steps from here to the farthest tip, as far as it matters."""
        n = 0
        while kids[i] and n < 5:
            i, n = kids[i][0], n + 1
        return n

    def thicken(self) -> None:
        """Each limb carries what grows from it: r^e is the sum over its children, with e such that the trunk comes out as asked."""
        n, order = len(self.p), np.argsort(-self.depth())

        def radii(e: float) -> np.ndarray:
            r = np.zeros(n)
            for i in order:
                # Every step carries a little of its own, so limbs taper between forks too.
                r[i] += s.thick**e * (1.0 if not self.kids[i] else 0.22)
                if self.parent[i] >= 0:
                    r[self.parent[i]] += r[i]
            return r ** (1 / e)

        s = self.s
        lo, hi = 1.05, 4.0
        foot = int(np.argmin(np.abs(self.p[:, 2] - 1.2) + 10 * (np.linalg.norm(self.p[:, :2], axis=1) > 0.8)))
        for _ in range(24):
            e = (lo + hi) / 2
            if radii(e)[foot] > s.trunk:
                lo = e
            else:
                hi = e
        self.r = radii(e)
        if s.broken:
            on = np.arange(self.stump + 1)  # The trunk was laid first.
            self.r[on] = np.maximum(self.r[on], s.trunk * (1.1 - 0.5 * self.p[on, 2] / s.height))
        self.plain = self.r.copy()
        for i in range(n):
            if np.linalg.norm(self.p[i][:2]) < 1 and self.p[i][2] < 1.2 + sum(s.ground[:2]):
                self.r[i] *= 1 + 0.42 * np.exp(-max(self.p[i][2] - sum(s.ground[:2]) * 0.95, 0) / 0.28)

    def depth(self) -> np.ndarray:
        d = np.zeros(len(self.p), int)
        for i, k in enumerate(self.parent):
            d[i] = d[k] + 1 if k >= 0 else 0
        return d

    def chains(self) -> list[list[int]]:
        """Every limb from where it leaves its parent to its tip, thickest first."""
        out, start = [], [(-1, i) for i, k in enumerate(self.parent) if k < 0]
        while start:
            base, i = start.pop()
            c = [base] if base >= 0 else []
            while True:
                c.append(i)
                kids = self.kids[i]
                if not kids:
                    break
                main = max(kids, key=lambda k: self.r[k] * (1.2 + unit(self.p[k] - self.p[i]) @ unit(self.p[i] - self.p[self.parent[i]] if self.parent[i] >= 0 else UP)))
                start += [(i, k) for k in kids if k != main]
                i = main
            out.append(c)
        return sorted(out, key=lambda c: -self.r[c[min(1, len(c) - 1)]])


def thin(p: np.ndarray, r: np.ndarray, slack: float) -> np.ndarray:
    """Which points of a line are needed to stay within `slack` of it (Douglas and Peucker), looser where it is thick."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way = unit(p[b] - p[a])
        off = p[a + 1 : b] - p[a]
        d = np.linalg.norm(off - (off @ way)[:, None] * way, axis=1) / (1 + r[a + 1 : b] * 6)
        k = int(d.argmax())
        if d[k] > slack:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.flatnonzero(keep)


def collar(k: Skeleton, c: list[int], p: np.ndarray, r: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    """How a limb leaves what bears it: it begins lower down inside it, turns outward, and is swollen where it comes out of the bark."""
    base, up = c[0], k.parent[c[0]]
    along = unit(k.p[base] - k.p[up])
    go = unit(p[1] - p[0])
    thick, own = float(k.plain[base]), float(r[1])
    lean = max(0.35, float(np.linalg.norm(go - along * (go @ along))))
    # Where its middle line leaves the bark, and how far down its foot reaches.
    leave = min(thick / lean, 0.7 * float(np.linalg.norm(p[1] - p[0])))
    foot = p[0] - along * own * (1.5 if go @ along > 0.35 else 0.8)
    more = [(foot, 1.35), (foot * 0.45 + (p[0] + go * leave) * 0.55 - along * own * 0.12, 1.5), (p[0] + go * (leave + own * 0.5), 1.22)]
    if leave + own * 2.6 < 0.85 * np.linalg.norm(p[1] - p[0]) and level == 0:
        more.append((p[0] + go * (leave + own * 2.0), 1.05))
    return np.vstack([[q for q, _ in more], p[1:]]), np.r_[[own * w for _, w in more], r[1:]]


def lie(h: Heap, p: np.ndarray, r: np.ndarray, rng: np.random.Generator, level: int, much: float = 1.0, load: np.ndarray | None = None) -> None:
    """Snow along the top of a limb: thick strips, broken where it is steep or the wind has been."""
    if len(p) < 2:
        return
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    gap = {0: float(np.clip(0.30 + 2 * r.mean(), 0.32, 0.5)), 1: 1.1, 2: 2.4}[level]
    n = max(2, round(long[-1] / gap) + 1)
    at = np.linspace(0, long[-1], n)
    q = np.stack([np.interp(at, long, p[:, k]) for k in range(3)], -1)
    w = np.interp(at, long, r)
    d = unit(np.gradient(q, axis=0))
    level_ = np.sqrt(np.clip(1 - d[:, 2] ** 2, 0, 1))
    much_ = np.interp(at, long, load) if load is not None else np.ones(n)
    keep = np.clip((level_ - 0.42) / 0.4, 0, 1) * much_ * much
    f = keep * (1 + (0.30 * np.sin(at * 5.1 + rng.uniform(0, 6)) + rng.uniform(-0.35, 0.35, n)) * (level == 0))
    f = np.where(keep < 0.12, 0, np.clip(f, 0.3, 1.5))
    if level == 0 and n > 5:
        f[rng.uniform(0, 1, n) < 0.06 + 0.35 * (1 - np.clip(keep, 0, 1))] = 0
    up = unit(UP - d * d[:, 2:3])
    side = np.cross(d, up)
    # One strip for each unbroken stretch.
    i = 0
    while i < n:
        if f[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < n and f[j + 1] > 0:
            j += 1
        a, b = max(0, i - 1) if level else i, min(n - 1, j + 1) if level else j
        i = j + 1
        if b - a < 1:
            continue
        k = np.arange(a, b + 1)
        s = np.maximum(f[k], 0.35)
        end = np.ones(len(k))
        end[0], end[-1] = 0.35, 0.35
        ww, hh = (w[k] * 1.04 + (0.006, 0.012, 0.02)[level]) * (0.5 + 0.5 * end), ((0.036, 0.044, 0.05)[level] + 0.46 * np.minimum(w[k], 0.13)) * s * end
        c, u, v = q[k], up[k], side[k]
        if level == 0 and w[k].max() > 0.045:
            prof = [(-0.78, 0.10, -0.1), (-1.06, 0.34, 0.45), (-0.55, 0.86, 0.95), (0.05, 1.0, 1.08), (0.6, 0.82, 0.9), (1.06, 0.34, 0.4), (0.78, 0.10, -0.1)]
        elif level == 0:
            prof = [(-1.05, 0.3, 0.05), (0.0, 0.6, 1.0), (1.05, 0.3, 0.05)]
        elif level == 1 and w[k].max() > 0.05:
            prof = [(-1.06, 0.1, 0.0), (0.0, 0.95, 1.0), (1.06, 0.1, 0.0)]
        else:
            # Seen from a distance: one strip, tipped so that it shows both from the side and from above.
            t = 1 if rng.uniform() < 0.5 else -1
            prof = [(-0.9 * t, 0.2, 0.0), (0.7 * t, 0.9, 1.3)][:: 1 if t > 0 else -1]
        rows = np.stack([c + v * (x * ww)[:, None] + u * (y * w[k] * 0.97 + z * hh)[:, None] for x, y, z in prof], 1)
        # Round to the light, however few its corners.
        n_ = np.stack([v * x * 0.9 + u * max(0.2, 1 - abs(x) * 0.8) for x, _, _ in prof], 1)
        h.put(rows.reshape(-1, 3), quads(len(k), len(prof)), "snow", 0.5, None, unit(n_.reshape(-1, 3)))


@dataclass
class Twig:
    p: np.ndarray
    wide: float
    side: np.ndarray
    small: list[np.ndarray]


def twigs(k: Skeleton, chains: list[list[int]]) -> list[Twig]:
    """Young wood: in pairs across from each other on a maple, each pair turned a quarter from the last, and one that carries the branch on."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 77)
    out: list[Twig] = []

    def one(at: np.ndarray, go: np.ndarray, long: float, wide: float) -> None:
        pts, d = [at], go
        for j in range(3):
            d = unit(d - UP * s.droop * (0.55 + 0.4 * j) * 0.8 + rng.normal(0, 0.2, 3))
            pts.append(pts[-1] + d * long * (0.36, 0.34, 0.30)[j])
        p = np.array(pts)
        side = unit(np.cross(p[-1] - p[0], rng.normal(size=3)))
        small = []
        for t, sign in ((1, 1), (1, -1), (2, 1), (2, -1)):
            if rng.uniform() < (0.85 if t == 1 else 0.6):
                way = unit(unit(p[t] - p[t - 1]) + side * sign * rng.uniform(0.6, 1.0) + rng.normal(0, 0.25, 3) - UP * s.droop * 0.7)
                small.append(np.array([p[t], p[t] + way * long * rng.uniform(0.28, 0.5) * (1 if t == 1 else 0.75)]))
        out.append(Twig(p, wide, side, small))

    for c in chains:
        p, r = k.p[c], k.r[c]
        if len(c) < 2:
            continue
        turn = rng.uniform(0, 6.28)
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        at = 0.25
        while at < long[-1]:
            i = min(int(np.searchsorted(long, at)), len(c) - 1)
            if r[i] < 0.034 and p[i][2] > s.low * 0.8:
                q = np.array([np.interp(at, long, p[:, j]) for j in range(3)])
                d = unit(p[i] - p[i - 1])
                a = unit(np.cross(d, UP + rng.normal(0, 0.05, 3)))
                b = np.cross(d, a)
                turn += 1.57 if s.pairs else 2.4
                for sign in (1, -1) if s.pairs else (1,):
                    if rng.uniform() < 0.86:
                        out_ = (np.cos(turn) * a + np.sin(turn) * b) * sign
                        one(q, unit(d * 0.85 + out_ * 0.8), s.twig * rng.uniform(0.6, 1.25), 0.011)
            at += rng.uniform(0.2, 0.42) / s.dense
        d = unit(p[-1] - p[-2])
        for j in range(2):
            one(p[-1], unit(d + rng.normal(0, 0.12 + 0.3 * j, 3)), s.twig * rng.uniform(0.9, 1.4), 0.013)
    order = rng.permutation(len(out))
    return [out[i] for i in order]


def build(s: Shape, near: Heap, far: Heap, speck: Heap, wood_tint: tuple[float, float, float] = (0.36, 0.36, 0.38)) -> Skeleton:
    k = Skeleton(s)
    k.grow()
    chains = k.chains()
    birch = s.bark == "bark_birch"

    def paint(p: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Young wood is darker and browner; old bark has its own colour."""
        t = np.clip((r - 0.02) / (0.03 if birch else 0.10), 0, 1)[:, None]
        old = np.array([0.5, 0.5, 0.5]) if birch else np.array(wood_tint)
        return (np.array([0.10, 0.075, 0.07]) if birch else np.array(wood_tint) * 0.72) * (1 - t) + old * t

    for level, h in enumerate((near, far, speck)):
        rng, slivers = np.random.default_rng(s.seed + 5), 0
        for c in chains:
            p, r = k.p[c].copy(), (k.plain if level else k.r)[c].copy()
            root = k.parent[c[0]] < 0
            if not root:
                r[0] = min(r[0], r[1] * 1.12)
            if not (root and s.broken):
                r[-1] *= 0.55
            if level == 0 and r[0] < 0.0:
                continue
            if level == 2 and not root and (r[1] < 0.034 or np.linalg.norm(p[-1] - p[0]) < 2.4):
                # From far off a branch is one sliver, but it hangs on its tree.
                if np.linalg.norm(p[-1] - p[0]) > 0.55 and slivers < 85:
                    slivers += 1
                    way = p[-1] - p[0]
                    ribbon(h, np.array([p[0], p[0] + way * 1.25]), np.array([0.05, 0]), np.cross(way, rng.normal(size=3)), "bark_maple", np.array(wood_tint) * 0.7)
                    if s.snow and slivers % 2 and abs(unit(way)[2]) < 0.93:
                        ribbon(h, np.array([p[0], p[0] + way * 1.1]) + UP * 0.035, np.array([0.05, 0]), UP + unit(np.cross(way, UP)), "snow")
                continue
            if level == 1 and not root and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 0.45:
                continue
            # The outermost wood goes on into a twig, so it need not end in a disc.
            i = thin(p, r, (0.028, 0.16, 0.35)[level])
            if root and level == 0:
                i = np.unique(np.r_[i, np.arange(min(7, len(p)))])
            p_, r_ = p[i], r[i]
            if not root and level < 2 and r_[1] > (0.018 if level == 0 else 0.05):
                p_, r_ = collar(k, c, p_, r_, level)
            if root and level == 0 and c[0] == 0:
                k.drawn = p_, r_
            if root and level == 0 and r_[1] > 0.045 and s.scale == 1:
                # Near the ground the bark has its own relief.
                top = min(2.0, max(s.fork * 0.8, 1.2))
                old = np.array([0.5, 0.5, 0.5]) if birch else np.array(wood_tint)
                sleeve(h, p_, r_, top, s.bark, old, 0.085 if not birch else 0.06, (0.004 if birch else 0.022) * min(1.0, r_[1] / 0.2), 0.14, np.random.default_rng(s.seed + 21), 1.2 if s.bark == "bark_maple" else 1.0, sum(s.ground[:2]) * 0.95)
                i = max(0, int(np.searchsorted(p_[:, 2], top - 0.15)) - 1)
                cut = np.array([np.interp(top - 0.15, p_[:, 2], p_[:, k]) for k in range(3)])
                r_ = np.r_[np.interp(top - 0.15, p_[:, 2], r_), r_[i + 1 :]]
                p_ = np.vstack([cut, p_[i + 1 :]])
            grades = [(0.13, 11, 5, 4), (0.06, 7, 3, 0), (0.03, 5, 3, 0), (0.0, 3, 0, 0)]
            start = 0
            while start < len(p_) - 1:
                g = next(g for g in grades if r_[start] >= g[0])
                end = start + 1
                while end < len(p_) - 1 and r_[end] >= g[0]:
                    end += 1
                q, w, sides = p_[start : end + 1], r_[start : end + 1], g[1 + level]
                bark = s.bark if not birch or w.max() > 0.022 else "bark_maple"
                if sides:
                    tube(h, q, np.maximum(w, 0.004), bark, sides, paint(q, w), None, 1.2 if bark == "bark_maple" else 1.0)
                else:
                    ribbon(h, q, np.maximum(2.3 * w, (0, 0.024, 0.045)[level]), np.cross(unit(q[-1] - q[0]), rng.normal(size=3)), bark, paint(q, w))
                start = end
            if s.snow and r[min(1, len(r) - 1)] > (0.007, 0.007, 0.03)[level]:
                # It lies on the limb as this level draws it, not on the finer one it came from.
                q, w = p_, r_
                if root:
                    a = int(np.argmax(q[:, 2] > 1.0))
                    q, w = q[a:], w[a:]
                if len(q) > 1:
                    lie(h, q, w, rng, level, s.snow)
    many = twigs(k, chains)
    count = min(s.twigs, len(many))
    for n, t in enumerate(many[:count]):
        dark = np.array([0.10, 0.075, 0.07]) if birch else np.array(wood_tint) * 0.6
        ribbon(near, t.p[[0, 1, 2, 3]] if n % 2 else t.p[[0, 1, 3]], t.wide * (np.array([1, 0.8, 0.55, 0]) if n % 2 else np.array([1, 0.75, 0])), t.side, "bark_maple", dark)
        for q in t.small:
            ribbon(near, q, np.array([t.wide * 0.62, 0]), np.cross(q[1] - q[0], t.p[-1] - t.p[0]) + 1e-3, "bark_maple", dark)
        if s.snow and n % 2 == 0:
            a = t.p[1] - t.p[0]
            if abs(unit(a)[2]) < 0.85:
                v = np.array([t.p[0], t.p[0] * 0.5 + t.p[1] * 0.5 + UP * 0.03, t.p[1], t.p[0] * 0.5 + t.p[1] * 0.5 - UP * 0.002 + unit(np.cross(a, UP)) * 0.012])
                near.put(v, np.array([(0, 3, 1), (3, 2, 1)]), "snow")
        for h, one_in, fat in ((far, max(1, count // 215), 2.3), (speck, max(1, count // 40), 4.0)):
            if n % one_in == 0:
                ribbon(h, t.p[[0, 3]], np.array([t.wide * fat, 0]), t.side, "bark_maple", dark)
                if h is far and t.small:
                    ribbon(h, t.small[0], np.array([t.wide * fat * 0.7, 0]), t.side + 0.3, "bark_maple", dark)
    foot(k, near, far)
    if s.broken:
        # Splinters where it broke, and snow on them.
        rng, top, r0 = np.random.default_rng(s.seed), k.p[k.stump], float(k.r[k.stump])
        for h, n in ((near, 9), (far, 4)):
            for j in range(n):
                a = j / n * 6.28 + rng.uniform(0, 0.4)
                out = np.array([np.cos(a), np.sin(a), 0])
                q = top + out * r0 * 0.8
                ribbon(h, np.array([q - UP * 0.1, q + UP * rng.uniform(0.1, 0.55) + out * 0.03]), np.array([r0 * 6.4 / n, 0]), np.cross(out, UP), s.bark, 0.3)
        dome(near, top, UP, r0 * 0.95, 0.12, rng, 9, 3)
    if s.scale != 1:
        k.p, k.r = k.p * s.scale, k.r * s.scale
        for h in (near, far, speck):
            h.verts = [v * s.scale for v in h.verts]
            h.uv = [v * s.scale for v in h.uv]
    for h in (near, far, speck):
        print("   ", {str(m): sum(len(q) for q, c in zip(h.t, h.mat) if list(PALETTE)[c[0]] == m) for m in ("snow", s.bark)}, "of", h.triangles, "twigs", count, "limbs", len(chains))
    return k


def foot(k: Skeleton, near: Heap, far: Heap) -> None:
    """Snow drifted up round the root, wedged into the big forks, and driven into the bark on one side of the trunk."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 9)
    if not s.snow:
        return
    for i in (i for i in range(len(k.p)) if k.r[i] > 0.05):
        for j in sorted(k.kids[i], key=lambda j: -k.r[j])[1:]:
            # Clots where a limb leaves what bears it.
            go = k.p[j] - k.p[i]
            if k.r[j] > 0.03 and np.linalg.norm(go[:2]) > 0.3 * np.linalg.norm(go):
                out = unit(go * [1, 1, 0])
                along = unit(go)
                n = 3 if k.r[j] > 0.06 else 2
                for m in range(n):
                    size = min(0.17, float(k.r[j]) * 1.0 + 0.025) * (1.1 - 0.24 * m) * rng.uniform(0.85, 1.15)
                    at = k.p[i] + along * (k.r[i] / max(0.35, float(np.linalg.norm(along[:2]))) + size * (0.25 + 0.8 * m)) + UP * k.r[j] * 1.1
                    dome(near, at, UP + out * 0.25 + rng.normal(0, 0.1, 3), size, size * 0.8, rng, 8, 2)
                    if m == 0 and k.r[j] > 0.05:
                        dome(far, at, UP + out * 0.25, size * 1.15, size * 0.95, rng, 5, 1)
    if s.trunk > 0.03 and s.scale == 1:
        q, w = k.drawn
        old = s.trunk > 0.15
        streaks(near, q, w, s.seed * 1.7, min(2.4, s.fork * 0.95), rng, 15 if old else 9, 15 if old else 10, sum(s.ground[:2]) * 0.95)
        bank([(near, 28 if old else 16, 6 if old else 5), (far, 10 if old else 7, 3)], q, w, s.seed * 1.7, rng, 0.07 + 0.32 * s.trunk, 0.24 + 0.75 * s.trunk, s.ground)


def mini(k: Skeleton, near: Heap, far: Heap, a: Asset) -> None:
    """Warm white minis wound round the trunk and out along the limbs, by someone patient who then ran out of string."""
    rng = np.random.default_rng(k.s.seed + 4)
    count, wire = 0, np.array([0.03, 0.07, 0.035])
    for n, c in enumerate(k.chains()[:9]):
        p, r = k.p[c], k.r[c]
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        end = long[-1] * (0.95 if n == 0 else rng.uniform(0.65, 0.9))
        s, turn, path, since = max(0.05, float(np.interp(0.04, p[:, 2], long)) if n == 0 else 0.02), rng.uniform(0, 6), [], 0.0
        while s < end:
            i = min(int(np.searchsorted(long, s)), len(c) - 1)
            q, w = np.array([np.interp(s, long, p[:, j]) for j in range(3)]), float(np.interp(s, long, r)) + 0.005
            d = unit(p[i] - p[max(i - 1, 0)])
            u = unit(np.cross(d, (0.3, 1.0, 0.1)))
            out = np.cos(turn) * u + np.sin(turn) * np.cross(d, u)
            at = q + out * w
            step = 0.0 if not path else float(np.linalg.norm(at - path[-1]))
            path.append(at)
            since += step
            if since > 0.062:
                since = 0.0
                a.bulb("mini", "white", at, unit(out + d * rng.normal(0, 0.5) + rng.normal(0, 0.35, 3)), count // 50, dead=rng.uniform() < 0.03 or 162 < count < 175, clear=True)
                count += 1
            turn += 1.35
            s += (0.045 if n == 0 else 0.075) / 6.28 * 1.35 * rng.uniform(0.7, 1.3)
        if len(path) > 2:
            tube(near, np.array(path), np.full(len(path), 0.0022), "plastic", 3, wire)


SHAPES: dict[str, Shape] = {
    "maple_1": Shape(11, 12.6, 6.0, 2.7, 0.30, [(2.6, 20, 42, 0.8), (2.9, 145, 48, 0.8), (3.0, 262, 38, 0.82), (3.9, 80, 52, 0.8), (4.6, 205, 50, 0.8), (5.4, 320, 54, 0.8)], crown=0.95),
    "maple_2": Shape(22, 13.8, 5.6, 3.4, 0.33, [(3.3, 70, 50, 0.8), (3.5, 190, 40, 0.8), (3.7, 310, 46, 0.8), (5.0, 10, 50, 0.8), (6.2, 130, 52, 0.8), (6.8, 250, 55, 0.8)], 3.6, lean=(0.5, -0.3), crown=1.1, every=1.05),
    "maple_3": Shape(33, 11.4, 6.2, 2.1, 0.32, [(2.0, 170, 56, 0.82), (2.3, 350, 44, 0.84), (2.5, 260, 34, 0.8), (3.4, 80, 40, 0.8), (4.2, 215, 48, 0.8)], 2.6, leader=0.6, lean=(-0.4, 0.4), crown=0.9),
    "maple_4": Shape(44, 14.0, 4.6, 4.4, 0.27, [(3.1, 120, 22, 0.7), (4.4, 30, 48, 0.8), (4.8, 240, 44, 0.8), (6.0, 140, 50, 0.8), (7.4, 320, 54, 0.8), (8.2, 60, 56, 0.8)], 4.4, lean=(0.3, 0.5), crown=1.15),
    "birch_1": Shape(55, 9.2, 2.3, 2.0, 0.085, [(2.0 + 0.62 * i, 137.5 * i, 50 + (i % 3) * 5, 0.95, 2.9 - 0.2 * i) for i in range(9)], 2.0, leader=0.9, lean=(0.7, 0.2), every=0.42, twig=0.8,
                     droop=0.32, pairs=False, dense=2.4, bark="bark_birch", twigs=780, snow=0.9, thick=0.006),
    "birch_2": Shape(66, 8.6, 2.6, 2.0, 0.08, [(2.2 + 0.7 * i, 200 + 137.5 * i, 52 + (i % 3) * 5, 0.95, 2.6 - 0.2 * i) for i in range(7)], 2.0, leader=0.88, lean=(-0.5, 0.3), every=0.7, twig=0.8,
                     droop=0.32, pairs=False, dense=2.4, bark="bark_birch", twigs=740, snow=0.9, thick=0.006, stems=[(20, 1.5, 8.0), (265, 1.3, 7.0)]),
    "snag_1": Shape(77, 7.6, 1.8, 2.5, 0.17, [(2.3, 40, 12, 1.2, 1.1), (3.1, 190, 20, 1.2, 0.7), (3.9, 290, 8, 1.2, 1.5), (4.8, 110, 25, 1.2, 0.8), (5.5, 230, 15, 1.2, 1.2), (6.3, 10, 30, 1.2, 0.6)], 2.0,
                    leader=1.0, lean=(0.45, -0.3), broken=True, twigs=30, twig=0.5, rise=-0.12, every=0.7, pairs=False, thick=0.012),
    "snag_2": Shape(88, 6.4, 1.3, 1.6, 0.05, [(1.5 + 0.5 * i, 137.5 * i, 42 + (i % 3) * 6, 1.0, 1.5 - 0.1 * i) for i in range(9)], 1.4, leader=0.93, lean=(0.5, 0.35), twigs=270, twig=0.6, every=0.35, dense=1.6, thick=0.006),
    "sapling_lit": Shape(99, 7.8, 3.0, 2.9, 0.11, [(2.8, 10, 42, 0.95), (3.1, 130, 46, 0.95), (3.4, 250, 40, 0.95), (4.1, 70, 52, 0.95), (4.7, 190, 54, 0.95), (5.2, 310, 56, 0.95)], 3.0, leader=0.75,
                         every=1.0, twigs=290, twig=0.95, thick=0.010, snow=0.85, scale=0.385),
}
for name, shape in SHAPES.items():
    shape.ground = snow_at(name)
