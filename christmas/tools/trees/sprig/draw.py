# /// script
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Three sprays of Norway spruce, laid out as LeafSet019 is (tools/trees/spruce.py PICTURE, tools/houses/green.py PICTURES): stem at the right, tip at the left. Every needle is drawn by itself: four-sided,
a little bent, lighter along its back. Our own work, nothing taken from anywhere. usage: uv run tools/trees/sprig/draw.py, then tools/kit/textures.py sprig"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

S, OUT = 4096, Path(__file__).resolve().parents[3] / "out/assets/textures/SpruceSet"
rng = np.random.default_rng(1225)
BOX = (
    (0.285, 0.715, 0.728, 0.942, (0.861, 0.846, 0.826), 0.21),
    (0.070, 0.900, 0.388, 0.692, (0.646, 0.545, 0.600), 0.32),
    (0.038, 0.935, 0.023, 0.359, (0.204, 0.200, 0.120), 0.34),
)
"""As PICTURE, and how long the spray is in metres."""
col, dep, nrm = (
    Image.new("RGB", (S, S), (40, 58, 34)),
    Image.new("L", (S, S), 0),
    Image.new("RGB", (S, S), (128, 128, 255)),
)
C, D, M = ImageDraw.Draw(col), ImageDraw.Draw(dep), ImageDraw.Draw(nrm)


def shape(p, w, c, n):
    """A tapered stroke along p (k, 2), half width w at each point."""
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    s = np.stack([-d[:, 1], d[:, 0]], -1)
    a, b = p + s * w[:, None], p - s * w[:, None]
    poly = [tuple(q) for q in np.vstack([a, b[::-1]])]
    C.polygon(poly, fill=tuple(int(x) for x in np.clip(c, 0, 255)))
    D.polygon(poly, fill=255)
    t = s.mean(0) * 0.55 * n[2]
    M.polygon(
        poly,
        fill=tuple(
            int(np.clip(128 + 110 * x, 0, 255))
            for x in (n[0] + t[0], -(n[1] + t[1]), 0.95)
        ),
    )
    mid = [
        tuple(q)
        for q in np.vstack(
            [p + s * w[:, None] * 0.25, (p - s * w[:, None] * 0.3)[::-1]]
        )
    ]
    C.polygon(mid, fill=tuple(int(x) for x in np.clip(np.array(c) * 1.24 + 4, 0, 255)))


def shoot(a, b, bend, mm, deep, age):
    """A twig from a to b (pixels) with needles all round; deep: 0 lying under, 1 on top; age: 1 last summer's growth, lighter."""
    k = np.linspace(0, 1, 14)[:, None]
    side = np.array([-(b - a)[1], (b - a)[0]])
    line = a + (b - a) * k + side * bend * (k * (1 - k)) * 1.0
    long = np.linalg.norm(b - a)
    at = lambda t: np.array([np.interp(t, k[:, 0], line[:, i]) for i in (0, 1)])
    way = np.arctan2(*(b - a)[::-1])
    many = int(long / mm / 0.8)
    todo = []
    for i in range(many):
        t = i / many
        for s in (-1, 1):
            todo.append(
                (
                    t + rng.uniform(0, 1 / many),
                    s * rng.uniform(0.55, 1.15) * (1 - 0.45 * t**3),
                    1,
                )
            )
        if i % 2:
            todo.append((t, rng.uniform(-0.5, 0.5), 2))
    for i in range(9):
        todo.append((rng.uniform(0.95, 1), rng.uniform(-0.6, 0.6), 1))
    tone = (
        np.array([49, 74, 42]) * (0.62 + 0.42 * deep) * rng.uniform(0.92, 1.08)
        + np.array([16, 20, 5]) * age * 0.7
    )

    def draw(kind):
        for t, turn, q in todo:
            if q != kind:
                continue
            l = (
                mm
                * rng.uniform(9.5, 14.5)
                * (1 - 0.35 * max(0, t - 0.8) / 0.2)
                * (0.72 if q == 2 else 1)
            )
            w = mm * rng.uniform(0.62, 0.82)
            p0 = at(t)
            u = way + turn
            e = u - np.sign(turn) * rng.uniform(0.1, 0.42)
            p = np.array(
                [
                    p0,
                    p0 + 0.5 * l * np.array([np.cos(u), np.sin(u)]),
                    p0
                    + 0.5 * l * np.array([np.cos(u), np.sin(u)])
                    + 0.5 * l * np.array([np.cos(e), np.sin(e)]),
                ]
            )
            f = rng.uniform(0.74, 1.26)
            c = tone * f + rng.normal(0, 2, 3)
            shape(
                np.array([p[0], (p[0] + p[1]) / 2, p[1], (p[1] + p[2]) / 2, p[2]]),
                w * np.array([0.7, 1, 1, 0.9, 0.18]),
                c,
                (0.35 * np.cos(u), 0.35 * np.sin(u), 1),
            )

    draw(1)
    shape(
        line,
        mm * np.linspace(1.5, 0.7, 14),
        np.array([74, 56, 38]) * (0.6 + 0.4 * deep),
        (0, 0, 1),
    )
    draw(2)


for u0, u1, v0, v1, stem, metres in BOX:
    mm = (u1 - u0) * S / metres / 1000
    P = lambda t: np.array(
        [(u1 + (u0 - u1) * t) * S, (1 - np.interp(t, (0, 0.5, 1), stem)) * S]  # noqa: B023
    )
    lo, hi = (1 - v1) * S + 16 * mm * 0.5, (1 - v0) * S - 16 * mm * 0.5
    ts = np.arange(0.07, 0.9, 0.033 / metres)
    side_ = []
    for i, t in enumerate(ts):
        for s in (-1, 1):
            t_ = t + rng.uniform(-0.01, 0.02) + (0.012 if s > 0 else 0)
            full = np.sin(np.pi * np.clip(0.12 + 0.88 * t_, 0, 1) ** 0.8) ** 0.55
            a = P(t_)
            ang = np.pi + s * rng.uniform(0.62, 0.86) * (1 - 0.3 * t_)
            room = (a[1] - lo) if np.sin(ang) < 0 else (hi - a[1])
            l = min(
                full * 0.36 * metres * 1000 * mm * rng.uniform(0.55, 1.12),
                room / abs(np.sin(ang)) * 0.97,
                (a[0] - u0 * S) / abs(np.cos(ang)) * 0.96 - 6 * mm,
            )
            if l > 14 * mm:
                side_.append(
                    (
                        a,
                        a + l * np.array([np.cos(ang), np.sin(ang)]),
                        s * rng.uniform(-0.05, 0.22),
                        l,
                    )
                )
    rng.shuffle(side_)
    for a, b, bend, l in side_:
        # Third order: short ones along the longer.
        d = (b - a) / l
        if l > 62 * mm and rng.random() < 0.5:
            for f in np.arange(0.35, 0.8, 24 * mm / l):
                for s in (-1, 1):
                    q = np.arctan2(d[1], d[0]) + s * rng.uniform(0.6, 0.8)
                    r = a + (b - a) * f
                    g = l * 0.33 * rng.uniform(0.7, 1.1) * (1.1 - f)
                    e = r + g * np.array([np.cos(q), np.sin(q)])
                    if lo < e[1] < hi and g > 10 * mm:
                        shoot(r, e, 0.05 * s, mm, 0.15, 0.6)
        shoot(a, b, bend, mm, rng.uniform(0.3, 0.75), rng.uniform(0.2, 0.9))
    for j in range(4):  # the stem itself, in pieces, along its bend
        shoot(
            P(max(0.0, j / 4 - 0.02)),
            P((j + 1) / 4 - (0.018 if j == 3 else 0) * 0.21 / metres * 3),
            0,
            mm,
            1.0,
            0.5 if j < 3 else 1,
        )
    shape(
        np.array([P(0), P(0.06), P(0.12)]),
        mm * np.array([2.4, 2.1, 1.8]),
        np.array([70, 54, 38]),
        (0, 0, 1),
    )
a = np.asarray(dep)
for name, im in (("color", col), ("opacity", dep), ("normalgl", nrm)):
    im.resize((2048, 2048), Image.LANCZOS).save(OUT / f"SpruceSet_{name}.png")
Image.fromarray(np.full((256, 256), 178, np.uint8)).resize((2048, 2048)).save(
    OUT / "SpruceSet_rough.png"
)
for u0, u1, v0, v1, *_ in BOX:
    print(
        f"covers {(a[int((1 - v1) * S) : int((1 - v0) * S), int(u0 * S) : int(u1 * S)] > 127).mean():.2f}"
    )
o = np.asarray(Image.open(OUT.parents[4] / "out/kit/tex/sprig_n.png").convert("RGB"))[
    ..., 2
]
n = len(o)
for u0, u1, v0, v1, *_ in BOX:
    print(
        f"was {(o[int((1 - v1) * n) : int((1 - v0) * n), int(u0 * n) : int(u1 * n)] > 127).mean():.2f}"
    )
