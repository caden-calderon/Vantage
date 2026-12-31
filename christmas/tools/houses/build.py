"""Builds houses. usage: tools/blender.sh -b --factory-startup -P tools/houses/build.py -- NAME ... [--nofar]"""

from __future__ import annotations

import collections
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "kit", HERE.parent / "rooms"):
    sys.path.insert(0, str(p))
import homes
import kit
from kit import Asset, fresh
from roof import snowfall
from shell import House
from unwrap import unwrap

kit.unwrap = unwrap if not os.environ.get("HOUSES_QUICK") else lambda _ob, _size: None  # without rooms it is only to look at
if "HOUSES_OUT" in os.environ:  # to try something without touching what others are using
    kit.KIT = Path(os.environ["HOUSES_OUT"])


def build(name: str, far: bool = True) -> None:
    t = time.time()
    fresh()
    a, rooms = Asset(name, house=True), {}
    for fine in (True, False):
        h = House(a, fine, rooms)
        homes.HOMES[name](h)
        snowfall(h)
        assert len(h.m.frames) == 1, "a frame was left open"
        if fine:  # rooms bring their own sounds: ours give way
            heard: list[dict] = []
            for s in a.sounds:
                if not any(s["kind"] == o["kind"] and sum((p - q) ** 2 for p, q in zip(s["at"], o["at"], strict=True)) < 49 for o in heard):
                    heard.append(s)
            a.sounds[:] = heard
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
