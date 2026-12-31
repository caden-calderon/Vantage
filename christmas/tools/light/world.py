"""What stands where and what shines, for everything in tools/light: the plan with its assets as triangles, every bulb and lamp as a light. No Blender, no graphics card.

Page axes (x right, y up, z toward the viewer), metres. Light is counted in table lamps of 60 W: `ground`, corners and houses hold the light falling on a square metre
(a lamp of 1.0 at distance d gives cos / (4 pi d d)), the air holds what passes through a point from all round (1 / (4 pi d d)). To compare with tools/kit/night.py: a white
surface there shows that number times NIGHT; its sky, on open ground, is SKY in our units.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KIT, LIGHT, PLAN = ROOT / "out/kit", ROOT / "out/light", ROOT / "plan"
sys.path.insert(0, str(ROOT / "tools/kit"))
from palette import PALETTE, SIZE, strength

NAMES = list(PALETTE)
KIND = [s.kind for s in PALETTE.values()]
W, D = map(float, json.loads((ROOT / "plan/plan.json").read_text())["tile"])
NIGHT = 26.0 / math.pi
"""Radiance in night.py of a white surface that gets one unit of light: 26 W a lamp, over pi."""
SKY = np.array([0.13, 0.24, 0.62]) * 0.028 * math.pi / 26
"""Light from night.py's sky on open level ground, in our units."""
SNOW = 0.8
CONE = (0.087, 0.32)
"""A street lamp shines down: nothing beyond this cosine from straight down, all of it that much further in. The same as a Blender spot of 170 degrees, blend 0.35."""


BUILT: dict[str, str] = {}
"""From the stamp of a shape with its layers lifted to the one it was built with: the packer's own, once it is loaded."""


def packer() -> dict:
    """tools/pack.py's own way of numbering circuits, placing things and standing in for assets that are still being made, so that page and light agree.
    It runs when imported, so everything above its last lines is taken."""
    text = (ROOT / "tools/pack.py").read_text()
    head, found, _ = text.partition("\nargs = sys.argv[1:]")
    if not found:
        raise SystemExit("tools/pack.py has changed: tools/light/world.py cannot find where its main part begins")
    space: dict = {"__name__": "pack", "__file__": str(ROOT / "tools/pack.py")}
    exec(compile(head, "tools/pack.py", "exec"), space)  # noqa: S102
    global BUILT
    BUILT = space["BUILT"]
    return space


@dataclass
class Light:
    at: np.ndarray
    rgb: np.ndarray
    """What it gives out, linear, table lamps; for sodium only the brightest channel counts."""
    size: float
    circuit: int
    kind: str
    buried: float = 0.0
    owner: int = -1


@dataclass
class Placed:
    asset: str
    circuit: int
    turn: np.ndarray
    at: np.ndarray
    thing: int = -1
    """Its number in plan.json's `things`, -1 for houses and trees."""
    tree: bool = False
    stand_in: bool = False
    parts: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    spot: str = ""
    """What the light of a thing is filed under."""

    def put(self, p: np.ndarray) -> np.ndarray:
        """From the asset's own Blender axes to the tile."""
        p = np.asarray(p, float)
        return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1) @ self.turn.T + self.at

    def way(self, d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, float)
        return np.stack([d[..., 0], d[..., 2], -d[..., 1]], -1) @ (self.turn / np.linalg.norm(self.turn[:, 0])).T


def everything(stand_ins: bool = False, say: bool = True, swap: dict[str, str] | None = None) -> list[Placed]:
    """All that is placed. What nobody has built yet is left out and named, or stood in for. swap: another asset in the place of one, to try things out."""
    pk = packer()
    out: list[Placed] = []
    gone: dict[str, int] = {}
    cache: dict[str, tuple] = {}
    for t, circuit, tree in pk["everything"]():
        name = (swap or {}).get(t["asset"], t["asset"])
        there = (KIT / f"{name}.npz").exists()
        if not there:
            gone[name] = gone.get(name, 0) + 1
            if not stand_ins:
                continue
        if name not in cache:
            cache[name] = pk["asset"](name)
        parts, info = cache[name][:2]
        i = -1 if tree or t["asset"] in pk["HOUSES"] else pk["PLAN"]["things"].index(t)
        out.append(Placed(name, circuit, pk["turn"](t["yaw"], t["scale"]), np.array([t["x"], t["y"], t["z"]], float), i, tree, not there, parts, info, spot(t) if i >= 0 else ""))
    old = sorted({p.asset for p in out if not p.stand_in and (KIT / f"{p.asset}.json").stat().st_mtime > (KIT / f"{p.asset}.npz").stat().st_mtime + 5})
    if say and old:
        print(f"Arrays older than the asset, run tools/kit/export.py: {', '.join(old)}", flush=True)
    if say and gone:
        print(("Stand-ins for " if stand_ins else "Not built yet, left out: ") + ", ".join(f"{k} ({v})" if v > 1 else k for k, v in sorted(gone.items())), flush=True)
    return out


def lights(placed: list[Placed], indoors: bool = False) -> list[Light]:
    """indoors: with the lamps that only stand for a far one (room "only light"), which nobody sees and which light nothing but the inside they belong to."""
    out = []
    for k, p in enumerate(placed):
        s = float(np.linalg.norm(p.turn[:, 0]))
        for b in p.info["bulbs"]:
            if b["dead"]:
                continue
            r, long = SIZE[b["kind"]]
            at = p.put(b["at"]) + p.way(b["dir"]) * long * 0.5 * s
            out.append(Light(at, np.array(strength(b["kind"], b["color"])), r, p.circuit, "bulb", b["buried"], k))
        for lamp in p.info["lamps"]:
            if lamp.get("room") == "only light" and not indoors:
                continue
            c = np.array(lamp["color"], float)
            # The patch under a lit window is what one remembers of such a night: more of it than there would be.
            more = 2.5 if lamp["kind"] == "window" else 1.0
            out.append(Light(p.put(lamp["at"]), c / (c @ (0.2126, 0.7152, 0.0722)) * lamp["much"] * more, lamp["size"], p.circuit, lamp["kind"], 0.0, k))
    return out


_mean: dict[int, np.ndarray] = {}


def albedo(mat: int) -> np.ndarray:
    """Mean linear colour of a material's texture."""
    if mat not in _mean:
        f = KIT / f"tex/{NAMES[mat]}_c.png"
        if f.exists():
            from PIL import Image
            v = np.asarray(Image.open(f).convert("RGB").resize((64, 64), Image.BOX)) / 255.0
        else:
            v = np.full((1, 1, 3), 0.5)
        _mean[mat] = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).reshape(-1, 3).mean(0)
    return _mean[mat]


def glow(rgb: np.ndarray) -> np.ndarray:
    """What of a buried bulb's light comes out of the snow over it: a third, and paler, since on its way through it mixes with everyone else's and with the wire's own warm white."""
    much = float(rgb @ np.array([0.2126, 0.7152, 0.0722]))
    return 0.34 * (0.72 * rgb + 0.28 * much * np.array([1.9, 0.78, 0.2]))


def spot(t: dict) -> str:
    """What the light of a thing of plan.json is filed under: what it is and where it stands. Not its number, which changes as soon as somebody puts something before it. As in tools/pack.py."""
    return f"{t['asset']}_{t['x']:.2f}_{t['z']:.2f}_{t['yaw']:.2f}"


def mark(part: dict[str, np.ndarray]) -> str:
    """Knows a shape again: light worked out for another one must not be laid on it."""
    own = hashlib.sha1(part["pos"].tobytes() + part["corner"].tobytes()).hexdigest()[:16]
    return BUILT.get(own, own)


def heights() -> np.ndarray:
    return np.load(PLAN / "ground.npy").astype(np.float32)


def land(step: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The ground as triangles over exactly one tile, `step` of the plan's cells wide. Coarse for shade: rays to far lights skim the ground, and on the plan's own 1.8 million triangles
    they took ten times as long. A coarse ground lies nowhere above the fine one, or the feet of the snow banks would be in the dark."""
    h = heights()
    if step > 1:
        from scipy import ndimage
        # Corner k lies between cells k - 1 and k: with `step` cells either way, all that its triangles cover.
        v = ndimage.minimum_filter(h, size=2 * step, origin=0, mode="wrap")[::step, ::step] - 0.01
    else:
        v = (h + np.roll(h, 1, 0) + np.roll(h, 1, 1) + np.roll(h, (1, 1), (0, 1))) / 4
    v = np.pad(v, ((0, 1), (0, 1)), mode="wrap")
    nz, nx = v.shape
    x, z = np.meshgrid(np.linspace(-W / 2, W / 2, nx), np.linspace(-D / 2, D / 2, nz))
    i = np.arange(nz * nx).reshape(nz, nx)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return np.stack([x, v, z], -1).reshape(-1, 3), np.concatenate([np.stack([a, c, b], -1), np.stack([a, d, c], -1)])


@dataclass
class Solid:
    """Triangles that cast shade."""
    pos: np.ndarray
    index: np.ndarray
    albedo: np.ndarray
    """Linear colour of each triangle, for light that bounces."""
    kind: np.ndarray
    """0 the ground, 1 a plain thing, 2 cloth, that lets light through."""
    own: np.ndarray
    """For the one thing asked about, which triangle of its own each is; -1 for everything else."""


def solid(placed: list[Placed], ground: bool = True, near: set[str] | None = None, wrap: bool = True, sparse: bool = False, whose: Placed | None = None) -> Solid:
    """sparse: trees far from every light as mere specks. near: names of assets taken as seen close by; the others as from afar. Whatever hangs over the tile's edge comes in again on the other side."""
    pos, index, colour, kind, own, at = [], [], [], [], [], 0
    if ground:
        p, f = land()
        pos.append(p), index.append(f), colour.append(np.full((len(f), 3), SNOW)), kind.append(np.zeros(len(f), np.uint8)), own.append(np.full(len(f), -1))
        at = len(p)
    through = np.array([k in ("lit", "screen") for k in KIND])
    cloth = np.array([k == "cloth" for k in KIND])
    ready: dict[tuple[str, str], tuple] = {}
    lamps = np.array([one.at for one in lights(placed)]) if sparse else np.zeros((0, 3))
    lamps = np.unique(np.round(lamps[:, [0, 2]] / 4), axis=0) * 4
    for o in placed:
        part = "near" if near and o.asset in near or "far" not in o.parts else "far"
        if sparse and o.tree and "speck" in o.parts and np.hypot(lamps[:, 0] - o.at[0], lamps[:, 1] - o.at[2]).min() > 26:
            part = "speck"
        if (o.asset, part) not in ready:
            a = o.parts[part]
            keep = np.flatnonzero(~through[a["mat"][a["index"][:, 0]]])
            f = a["index"][keep].astype(np.int64)
            used, back = np.unique(f, return_inverse=True)
            m = a["mat"][f[:, 0]]
            tone = np.stack([albedo(int(k)) for k in range(int(m.max()) + 1)])[m] if len(m) else np.zeros((0, 3))
            tone = np.clip(tone * a["tint"][f].mean(1)[:, :3] / 127.5, 0, 0.92)
            ready[o.asset, part] = a["pos"][used], back.reshape(-1, 3), tone, np.where(cloth[m], 2, 1).astype(np.uint8), keep
        p, f, tone, k, keep = ready[o.asset, part]
        if not len(f):
            continue
        p = o.put(p)
        lo, hi = p.min(0), p.max(0)
        for sx in (-W, 0, W) if wrap else (0,):
            for sz in (-D, 0, D) if wrap else (0,):
                if lo[0] + sx < W / 2 and hi[0] + sx > -W / 2 and lo[2] + sz < D / 2 and hi[2] + sz > -D / 2:
                    pos.append(p + (sx, 0, sz)), index.append(f + at), colour.append(tone), kind.append(k), own.append(keep if o is whose else np.full(len(f), -1))
                    at += len(p)
    return Solid(np.concatenate(pos).astype(np.float32), np.concatenate(index).astype(np.int32), np.concatenate(colour).astype(np.float32), np.concatenate(kind), np.concatenate(own).astype(np.int32))


def indoors(placed: list[Placed], per: int) -> np.ndarray:
    """Which cells of 1/per m lie under a house's walls: its footprints that nobody can step over."""
    from PIL import Image, ImageDraw
    lots = {lot["name"] for lot in json.loads((PLAN / "plan.json").read_text())["lots"]}
    im = Image.new("L", (int(W * per), int(D * per)))
    draw = ImageDraw.Draw(im)
    for o in placed:
        for s in o.info.get("floors", []):
            if s["kind"] != "snow":
                q = o.put(np.array([[*v, 0] for v in s["poly"]], float))
                draw.polygon([((x + W / 2) * per - 0.5, (z + D / 2) * per - 0.5) for x, _, z in q], fill=1)
        if o.asset.endswith("_in"):  # stairs, closets and the thickness of walls have no floor of their own, and are indoors all the same
            v = np.array([q for s in o.info["solids"] for q in s.get("poly", [])], float)
            (x0, y0), (x1, y1) = v.min(0), v.max(0)
            q = o.put(np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float))
            draw.polygon([((x + W / 2) * per - 0.5, (z + D / 2) * per - 0.5) for x, _, z in q], fill=1)
        if o.asset in lots or o.info.get("house") or o.asset == "hut":
            for s in o.info["solids"]:
                if "poly" in s and s.get("top", 9) > 2:
                    q = np.array([[*v, 0] for v in s["poly"]], float)
                    # Handrails and chimneys are walls to a walker, but nobody lives in them.
                    if abs((q[:, 0] * np.roll(q[:, 1], 1) - q[:, 1] * np.roll(q[:, 0], 1)).sum()) / 2 < 5:
                        continue
                    q = o.put(q)
                    draw.polygon([((x + W / 2) * per - 0.5, (z + D / 2) * per - 0.5) for x, _, z in q], fill=1)
    return np.asarray(im) > 0
