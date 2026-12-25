"""How a bare tree grows. The trunk and its limbs come first, one by one, with the bends old wood has; then the crown is filled by space colonisation: points of light hang in the outline
the tree is to have, the nearest wood grows toward them, and a point is gone once wood has reached it. So no two branches fight for one place, gaps stay between the limbs, and the outline is
the crown's. How thick the wood is follows from what hangs on it (the pipe model); the exponent is chosen so that the trunk comes out as asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from heap import UP, lumps, unit


@dataclass
class Shape:
    seed: int
    height: float
    spread: float
    """Radius of the crown where it is widest."""
    trunk: float
    """Radius at breast height, over the snow."""
    low: float
    """Lowest the crown comes."""
    widest: float = 0.42
    """Where it is widest, 0 at its lowest and 1 at its top."""
    full: float = 0.6
    """Its outline: 1 pointed at both ends, 0.4 a barrel."""
    limbs: list[tuple[float, float, float, float]] = field(default_factory=list)
    """(metres up the trunk, way round in degrees, degrees above level, how long, metres)"""
    leader: float = 0.8
    """How far up the trunk goes on as one, against the whole height."""
    lean: tuple[float, float] = (0.0, 0.0)
    """How far the top stands from the foot."""
    bow: float = 0.0
    """How much of the lean is made good again by a trunk that turns up."""
    wander: float = 0.05
    crook: float = 0.22
    """How hard old limbs bend at their elbows."""
    sag: float = 0.0
    """Limbs come down along their middle before their ends turn up."""
    rise: float = 0.35
    """How strongly young wood turns to the sky; below 0 it hangs."""
    light: int = 1500
    """Points of light in the crown: about two branches come of three."""
    reach: float = 0.46
    """How near wood comes to a point before it is gone: how far branches keep from one another."""
    step: float = 0.2
    tip: float = 0.0045
    """Radius of the outermost branches."""
    stems: list[tuple[float, float, float, float]] = field(default_factory=list)
    """More trunks from the same root: (way round in degrees, metres its top stands off, height, how thick against the first)."""
    part: float = 0.0
    """How high up the stems part from one another."""
    shoots: int = 0
    """Straight young shoots out of old wood, in tufts."""
    stubs: int = 4
    """Dead ends of limbs that came off."""
    burls: int = 1
    twig: float = 0.42
    """Metres, the longest."""
    dense: float = 1.0
    pairs: bool = True
    curl: float = 0.5
    """Twigs turn up at their ends; below 0 they hang."""
    knots: float = 0.2
    """How crooked twigs are."""
    kind: str = "maple"
    """Which bark: maple, oak, birch, dead."""
    broken: bool = False
    snow: float = 1.0
    ground: tuple[float, float, float] = (0.0, 0.0, 1.0)
    scale: float = 1.0
    stands: bool = False
    """It stands about as a thing and not in the woods: the page draws fronts only of those, so all its wood is round and all its snow closed."""
    budget: tuple[int, int, int] = (32500, 2800, 250)
    """Triangles for near, far and speck, all in all."""


class Skeleton:
    """Nodes with a parent each. `p` places, `r` radii, `kids`, and `old`: trunk and limbs, laid before the crown was filled."""

    def __init__(self, s: Shape) -> None:
        self.s, self.rng = s, np.random.default_rng(s.seed)
        self.pos: list[np.ndarray] = []
        self.up: list[int] = []
        self.trunks: list[list[int]] = []
        self.limbs: list[list[int]] = []
        self.dead: list[tuple[int, np.ndarray, float]] = []
        """Stubs: where they stand, which way, how long."""

    def node(self, p: np.ndarray, parent: int) -> int:
        self.pos.append(np.asarray(p, float))
        self.up.append(parent)
        return len(self.pos) - 1

    def grow(self) -> None:
        s = self.s
        self.trunk(0.0, 0.0, s.height, -1)
        for turn, away, tall, _ in s.stems:
            self.trunk(np.radians(turn), away, tall, 0)
        for h, turn, up, long in s.limbs:
            t = self.trunks[0]
            i = t[int(np.argmin([abs(self.pos[k][2] - h) for k in t]))]
            a, e = np.radians(turn), np.radians(up)
            self.limb(i, np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), long, 1)
        self.old = len(self.pos)
        if s.light:
            self.fill()
        self.settle()
        self.thicken()

    def trunk(self, turn: float, away: float, tall: float, root: int) -> None:
        s, rng = self.s, self.rng
        top = tall * s.leader
        f = rng.uniform(0, 6.28, 6)
        line, last = [], -1
        if away and s.part > 0.3:
            # It parts from the first trunk higher up.
            t = self.trunks[0]
            last = t[int(np.argmin([abs(self.pos[k][2] - s.part) for k in t]))]
            line.append(last)
        start = self.pos[last][2] + s.step * 1.4 if last >= 0 else -0.35
        base = self.pos[last][:2] if last >= 0 else np.array([np.cos(turn), np.sin(turn)]) * (0.10 + s.trunk * 1.1) * bool(away)
        z = start
        while z < top:
            k = np.clip(max(z, 0) / s.height, 0, 1)
            m = np.clip((z - max(start, 0)) / max(top - start, 1), 0, 1)
            lean = np.array(s.lean) * (k * (1 + s.bow) - s.bow * k**2.2)
            bend = s.wander * s.height * np.array([np.sin(z * 0.62 + f[0]) + 0.45 * np.sin(z * 1.55 + f[1]), np.sin(z * 0.55 + f[2]) + 0.45 * np.sin(z * 1.75 + f[3])]) * min(1.0, max(z, 0) / 2.5) * 0.32
            off = np.array([np.cos(turn), np.sin(turn)]) * away * m**0.75
            here = base + off + bend + (lean if last < 0 or not line or not away else lean - np.array(s.lean) * np.clip(start / s.height, 0, 1))
            last = self.node(np.array([*here, z]), last)
            line.append(last)
            z += s.step * (1.0 if z > 0 else 0.9)
        self.trunks.append(line)

    def limb(self, i: int, d: np.ndarray, long: float, order: int) -> None:
        """An old limb: it goes its way in straight reaches with an elbow between, gives off a strong side limb at some of them, on the outer side of the bend, and comes up at its end."""
        s, rng = self.s, self.rng
        line, p, gone, next_, side = [i], self.pos[i], 0.0, rng.uniform(0.5, 0.9), rng.choice([-1.0, 1.0])
        last = i
        d = unit(d)
        while gone < long:
            t = gone / long
            if gone > next_:
                across = unit(np.cross(d, UP) + rng.normal(0, 0.35, 3))
                turn = s.crook * rng.uniform(0.6, 1.5) * side
                if order < 3 and long - gone > 1.3 and rng.uniform() < 0.8:
                    go = unit(d - across * side * rng.uniform(0.55, 0.95) + UP * rng.uniform(-0.05, 0.3))
                    self.limb(last, go, (long - gone) * rng.uniform(0.55, 0.9), order + 1)
                d = unit(d + across * turn)
                side = -side if rng.uniform() < 0.8 else side
                next_ = gone + rng.uniform(0.6, 1.25)
            # Heavy wood comes down along its middle; what is young turns up to the light.
            d = unit(d + UP * (s.rise * 0.16 * max(0.0, t * 1.7 - 0.5) - s.sag * 0.10 * np.sin(np.pi * min(1.0, t * 1.4))) + rng.normal(0, 0.05, 3))
            p = p + d * s.step
            last = self.node(p, last)
            line.append(last)
            gone += s.step
        self.limbs.append(line)

    def edge(self, p: np.ndarray) -> np.ndarray:
        """0 at the middle line of the crown, 1 at its outline."""
        s = self.s
        t = np.clip((p[..., 2] - s.low) / (s.height - s.low), 1e-3, 1 - 1e-3)
        power = np.log(0.5) / np.log(s.widest)
        wide = s.spread * np.sin(np.pi * t**power) ** s.full
        k = np.clip(p[..., 2:3] / s.height, 0, 1)
        c = np.array(s.lean) * (k * (1 + s.bow) - s.bow * k**2.2)
        q = p[..., :2] - c
        a = np.arctan2(q[..., 1], q[..., 0])
        wide = wide * (1 + 0.10 * np.sin(2 * a + s.seed) + 0.09 * np.sin(3 * a + p[..., 2] * 0.5 + s.seed * 2.3))
        out = np.linalg.norm(q, axis=-1) / np.maximum(wide, 0.05)
        return np.where((p[..., 2] < s.low) | (p[..., 2] > s.height), 9.0, out)

    def fill(self) -> None:
        s, rng = self.s, self.rng
        # Light hangs mostly in the outer half of the crown, and in clouds with gaps between.
        q = rng.uniform([-1, -1, 0], [1, 1, 1], (s.light * 14, 3)) * [s.spread * 1.35, s.spread * 1.35, s.height - s.low] + [0, 0, s.low]
        k = np.clip(q[:, 2:3] / s.height, 0, 1)
        q[:, :2] += np.array(s.lean) * (k * (1 + s.bow) - s.bow * k**2.2)
        e = self.edge(q)
        cloud = lumps(q, s.spread * 0.55, s.seed + 3)
        ok = (e < 1) & (rng.uniform(size=len(q)) < 0.25 + 0.75 * e**1.5) & (cloud > -0.55)
        far = q[ok][: s.light]
        pos = np.array(self.pos)
        # Trunks only give off what is left to them up in the crown.
        able = np.ones(len(pos), bool)
        for t in self.trunks:
            for i in t:
                able[i] = pos[i][2] > s.low * 0.92
        near, who = np.full(len(far), 1e9), np.zeros(len(far), int)

        def ask(new: np.ndarray) -> None:
            new = new[able[new]]
            for a in range(0, len(new), 400):
                n = new[a : a + 400]
                d = np.linalg.norm(far[:, None] - pos[n][None], axis=2)
                k = d.argmin(1)
                m = d[np.arange(len(far)), k]
                better = m < near
                near[better], who[better] = m[better], n[k[better]]

        ask(np.arange(len(pos)))
        way = {}
        for i, k in enumerate(self.up):
            way[i] = unit(pos[i] - pos[k]) if k >= 0 else UP
        tried: dict[int, list[np.ndarray]] = {}
        many = np.zeros(20000, int)
        for k in self.up:
            many[max(k, 0)] += 1
        for _ in range(170):
            live = near > s.reach
            if not live.any():
                break
            far, near, who = far[live], near[live], who[live]
            on = near < 3.2
            if not on.any():
                break
            new = []
            for i in np.unique(who[on]):
                to = unit(far[on & (who == i)] - pos[i]).mean(0)
                if np.linalg.norm(to) < 0.08 or many[i] > 3:
                    who_ = who == i
                    near[who_ & (rng.uniform(size=len(near)) < 0.5)] = 0.0
                    continue
                d = unit(unit(to) + way[i] * 0.75 + UP * s.rise * 0.32 + rng.normal(0, 0.13, 3))
                if any(d @ t > 0.93 for t in tried.get(i, [])):
                    near[who == i] = 0.0  # Been there: it would only do the same again.
                    continue
                tried.setdefault(i, []).append(d)
                n = self.node(pos[i] + d * s.step * rng.uniform(0.8, 1.15), int(i))
                many[i] += 1
                way[n] = d
                new.append(n)
            if not new:
                continue
            pos, able = np.array(self.pos), np.r_[able, np.ones(len(new), bool)]
            ask(np.array(new))

    def settle(self) -> None:
        """Takes out what the growing left of stairs, and puts in the small bends wood has."""
        rng = self.rng
        pos, up = np.array(self.pos), np.array(self.up)
        kids: list[list[int]] = [[] for _ in pos]
        for i, k in enumerate(up):
            if k >= 0:
                kids[k].append(i)
        for _ in range(2):
            new = pos.copy()
            for i, k in enumerate(up):
                if k >= 0 and kids[i] and pos[i][2] > 0.8:
                    on = max(kids[i], key=lambda j: unit(pos[j] - pos[i]) @ unit(pos[i] - pos[k]))
                    new[i] = pos[i] * 0.5 + (pos[k] + pos[on]) * 0.25
            pos = new
        bend = rng.normal(0, 0.017, pos.shape)
        bend[: self.old] *= 0.6
        pos += bend * (pos[:, 2:] > 1.2)
        self.p, self.parent, self.kids = pos, up, kids

    def thicken(self) -> None:
        s, n = self.s, len(self.p)
        own = np.full(n, 1.0)
        for (_, _, _, much), t in zip(s.stems, self.trunks[1:]):
            own[t] *= much
        far = np.zeros(n)
        for i in range(n):
            if self.parent[i] >= 0:
                far[i] = far[self.parent[i]] + 1
        order = np.argsort(-far, kind="stable")

        def radii(e: float) -> np.ndarray:
            r = np.zeros(n)
            for i in order:
                # Every step carries a little of its own, so limbs taper between forks too.
                r[i] += s.tip**e * (1.0 if not self.kids[i] else 0.16)
                if self.parent[i] >= 0:
                    r[self.parent[i]] += r[i]
            return r ** (1 / e)

        foot = self.trunks[0][int(np.argmin([abs(self.p[k][2] - 1.2 - sum(s.ground[:2])) for k in self.trunks[0]]))]
        lo, hi = 0.9, 4.5
        for _ in range(18):
            e = (lo + hi) / 2
            lo, hi = (e, hi) if radii(e)[foot] > s.trunk else (lo, e)
        r = radii(e)
        # A trunk loses girth evenly on its way up, whatever leaves it.
        for j, t in enumerate(self.trunks):
            much = 1.0 if j == 0 else s.stems[j - 1][3]
            z = self.p[t, 2]
            least = s.trunk * much * np.clip(1.08 - (0.55 if s.broken else 0.92) * z / (s.height * s.leader), 0.05, 1.1)
            r[t] = np.maximum(r[t], least)
        if s.broken:
            # Nothing hangs on its limbs any more to say how thick they were.
            for j, line in enumerate(self.limbs):
                r[line[1:]] = s.trunk * (0.34 - 0.03 * (j % 4)) * np.linspace(1, 0.4, len(line) - 1)
        self.r = r

    def chains(self) -> list[list[int]]:
        """Every limb from the node it leaves to its tip; what bears most goes on as the limb, unless something else goes on much straighter. Thickest first."""
        out, start = [], [(-1, i) for i, k in enumerate(self.parent) if k < 0]
        while start:
            base, i = start.pop()
            c = [base] if base >= 0 else []
            while True:
                c.append(i)
                kids = self.kids[i]
                if not kids:
                    break
                on = unit(self.p[i] - self.p[self.parent[i]]) if self.parent[i] >= 0 else UP
                main = max(kids, key=lambda k: self.r[k] * (1.3 + unit(self.p[k] - self.p[i]) @ on))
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
