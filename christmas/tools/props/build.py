"""Builds props. usage: tools/blender-gpu.sh -b --factory-startup -P tools/props/build.py -- NAME ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import Asset, fresh, srgb  # noqa: E402


def mailbox() -> Asset:
    a = Asset("mailbox")
    p = a.near
    p.bevel_box((-0.05, -0.05, 0), (0.05, 0.05, 1.05), 0.008, "wood_raw")
    p.push((0, 0, 1.05))
    n = 10
    import numpy as np
    prof = [(-0.085, 0.0), (0.085, 0.0), *[(0.085 * np.cos(t), 0.12 + 0.085 * np.sin(t)) for t in np.linspace(0, np.pi, n)]]
    ring = lambda y: np.array([(x, y, z) for x, z in prof])  # noqa: E731
    v = np.vstack([ring(-0.26), ring(0.24)])
    m = len(prof)
    p.add(v, [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "metal", srgb("#c9c9c6", "metal"))
    p.add(ring(-0.26), [range(m)[::-1]], "metal", srgb("#c9c9c6", "metal"))
    p.add(ring(0.24), [range(m)], "metal", srgb("#c9c9c6", "metal"))
    p.box((0.088, 0.02, 0.1), (0.094, 0.05, 0.24), "paint", srgb("#b01818"))
    p.snow([(-0.075, -0.25, 0.19), (0.075, -0.25, 0.19), (0.075, 0.23, 0.19), (-0.075, 0.23, 0.19)], 0.11, 0.02, 0.05, 0.004)
    p.pop()
    for i, c in enumerate(("red", "blue", "green", "orange", "amber", "white")):
        a.bulb("c9", c, (-0.4 + 0.16 * i, -0.28, 0.35), (0, 0, -1))
    a.solid_circle((0, 0), 0.14, 1.2)
    a.far_from_near(0.25)
    return a


for name in sys.argv[sys.argv.index("--") + 1 :]:
    fresh()
    globals()[name]().save()
