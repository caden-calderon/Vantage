"""Builds `record_lp`, the record that has run out and still turns: a thing of its own, so that the page can turn it (src/world/moving.ts). usage: tools/blender.sh -b --factory-startup -P tools/blue/brecord.py
BLUE_OUT=DIR writes there instead of out/kit. Where it lies is said by `blue_in` ("spin")."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "gran", HERE):
    sys.path.insert(0, str(q))
import kit
from bliving import record
from kit import Asset, fresh

if "BLUE_OUT" in os.environ:
    kit.KIT = Path(os.environ["BLUE_OUT"]).resolve()
fresh()
a = Asset("record_lp")
record(a.near)
a.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
a.save()
# One version only: it is never seen from afar.
col, note = bpy.data.collections["record_lp"], kit.KIT / "record_lp.json"
bpy.data.objects.remove(col.objects["record_lp.far"])
bpy.data.libraries.write(str(kit.KIT / "record_lp.blend"), {col}, fake_user=True, compress=True)
info = json.loads(note.read_text())
del info["triangles"]["far"]
note.write_text(json.dumps(info))
