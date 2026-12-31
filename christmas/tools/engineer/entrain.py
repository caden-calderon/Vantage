"""The engine and cars as assets of their own, so that the page can let them run (src/world/moving.ts): engineer_engine, engineer_tender, engineer_boxcar, engineer_gondola, engineer_caboose; and what the wagon carries: engineer_star, engineer_packet. usage: tools/blender.sh -b --factory-startup -P tools/engineer/entrain.py
HOUSE_OUT=DIR writes there instead of out/kit. Each stands on the rails' top at its origin, its nose toward -y, as `train_engine` does; how long each is and how far apart they go is in `half` of its JSON."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "props", HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "gran", HERE.parent / "blue", HERE):
    sys.path.insert(0, str(q))
import encars
import enpost
import kit
from kit import Asset, fresh
from things import at

if "HOUSE_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSE_OUT"]).resolve()
LOADS = {"star": enpost.star_load, "packet": enpost.packet_load}
"""What rides in the open wagon while it is on its way, each an asset of its own that stands where the wagon stands."""


def load(name: str, p: kit.Mesh) -> None:
    with at(p, (0, 0, 0.0158)):
        LOADS[name](p)


for name in ("engine", "tender", "boxcar", "gondola", "caboose", *LOADS):
    fresh()
    a = Asset(f"engineer_{name}")
    with at(a.near, yaw=-90):
        load(name, a.near) if name in LOADS else getattr(encars, name)(a.near)
    a.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
    a.save()
    # One version only: it is never seen from afar.
    col, note = bpy.data.collections[a.name], kit.KIT / f"{a.name}.json"
    bpy.data.objects.remove(col.objects[f"{a.name}.far"])
    bpy.data.libraries.write(str(kit.KIT / f"{a.name}.blend"), {col}, fake_user=True, compress=True)
    info = json.loads(note.read_text())
    del info["triangles"]["far"]
    if name not in LOADS:
        info["half"] = {"behind": encars.LONG[name][0], "before": encars.LONG[name][1], "coupling": encars.HOOK - 0.0015}
    note.write_text(json.dumps(info))
