"""Builds houses. usage: tools/blender.sh -b --factory-startup -P tools/houses/build.py -- NAME ... [--nofar]"""

from __future__ import annotations

import collections
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "kit", HERE.parent / "rooms"):
    sys.path.insert(0, str(p))
import homes  # noqa: E402
import kit  # noqa: E402
from kit import Asset, fresh  # noqa: E402
from roof import snowfall  # noqa: E402
from shell import House  # noqa: E402
from unwrap import unwrap  # noqa: E402

kit.unwrap = unwrap


def build(name: str, far: bool = True) -> None:
    t = time.time()
    fresh()
    a, rooms = Asset(name, house=True), {}
    for fine in (True, False):
        h = House(a, fine, rooms)
        homes.HOMES[name](h)
        snowfall(h)
        assert len(h.m.frames) == 1, "a frame was left open"
        by = collections.Counter()
        for f, mat in zip(h.m.faces, h.m.mats):
            by[mat] += len(f) - 2
        print(f"  {'near' if fine else 'far'} {h.m.triangles}:", ", ".join(f"{k} {v}" for k, v in by.most_common(9)), flush=True)
    kinds = collections.Counter(b["kind"] for b in a.bulbs)
    print(f"  bulbs {dict(kinds)}, strings {len({b['string'] for b in a.bulbs})}, {time.time() - t:.0f} s before unwrapping", flush=True)
    a.save()
    print(f"  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    for word in sys.argv[sys.argv.index("--") + 1 :]:
        build(word)
