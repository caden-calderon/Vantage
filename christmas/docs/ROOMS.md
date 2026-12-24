# How to furnish a house one can walk into

Read first: docs/ROUND2.md ("Rules for all", "The house one can walk into"), docs/STORIES.md (row `ladder`), then `tools/home/`: `layout.py` (the plan in numbers), `walls.py` (`on`, colours), `small.py` (handwriting `write`, `photo`,
`cable`, `coil`, `carton`, `tape`, `garment`, `folded`, `sheet`, `spill`, `blob`...), and **`living.py`, which shows how a room is done here**. Pieces to reuse: `tools/rooms/things.py`, `rooms.py`, `trees.py`, `borrow.py` (import
them; what you must change, copy into your own file). Contract in code: `tools/kit/kit.py`, materials `tools/kit/palette.py` (you may use no other names). Plan as a picture: `tools/home/draw.py` makes `out/home/plan.png`.

## The family
(The first one, `ladder`.) A ranch of 1965, Christmas Eve about 1996, near midnight. Father repairs everything himself; he was hanging the lights outside. Mother is a nurse, on night shift now. A girl of eight films everything; the camcorder the visitor holds is hers
and theirs. A baby brother, about ten months. Tidy where it shows. Everybody has just left: warm, cozy, 20% uneasy, no people, no scares, no threat. Nothing written says the story out loud. No brands, no copyrighted characters.

## How
- Your file is `tools/home/YOURROOM.py` with a function named after each room, taking the Asset: `def bath(a: Asset) -> None`. World axes of the plan (metres), **floor at z 0**; build.py lifts it. Start with `first = len(a.near.faces)`
  and end with `woven(p, first)` from living.py. Every `push` needs its `pop` (use `at`, `on`).
- Build: `HOME_OUT=$PWD/out/home/YOU ~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/home/build.py -- --only ROOM` (some seconds). **Never build without HOME_OUT**: out/kit belongs to the house builder.
- Look: `HOME_OUT=$PWD/out/home/YOU tools/home/look.sh VIEW VIEW ... -- --even` for shapes and colours; without `--even` by the house's own lamps. Views by name in look.py or `x,y,z>x,y,z@FOV` (eyes at z 2.0, floor at 0.38, in kit axes).
  Read `$HOME_OUT/look/sheet.png`. Look after every change, up close too (the page's wheel zooms 12 times), and be hard on it. Keep one look under a minute: 3 to 6 views, 480x270 to 640x360, 6 to 16 samples.
- Real objects with thickness, wear, clutter; a little askew, never floating, nothing poking through anything. Round what a hand finds round (`bevel_box`, `puff`, `lathe`). Each room rewards a minute's looking and has ONE thing half done.
- Light only from lamps a family would have left on: `Asset.lamp` / `things.lamp_table` (a 60 W lamp is 1.0; ours are 0.1 to 0.4), old bulbs through `Asset.bulb`. Warm islands, dim corners. `room=` the room's name.
- `a.solid_box/solid_circle/solid_poly` (frames apply, `top` = height) for what a body cannot walk through. A body is 0.27 m in radius: ways stay 0.8 m wide, door to every point of interest; do not block doors. Nothing for things under 0.15 m.
- Triangles: keep your budget (build.py prints it per room). Spend on what is at eye and table height.
- Windows: hole and sill board are there; you hang what hangs before them (curtains stay clear of the glass, inside the room). A window that is drawn shut wants a lamp of kind `window` 0.35 m outside it, as `behind()` in tools/houses/shell.py has
  it, so that the snow outside gets its light.
- Python: type hints, dense and commented in the style of the files already there, `uvx ruff check tools/home/YOURROOM.py` clean.
- Write only `tools/home/YOURROOM.py` and `out/home/YOU/`. If something in walls.py, small.py, layout.py or build.py stands in your way, say so in the report and work round it. No git. Start no agents. Do not touch the dev server.
- Machine is shared: one Blender build or one look.sh at a time.

Report, short: what is in the room, the half-done thing, triangles, lamps (where, how much), the path of your best sheet(s), what is still weak.
