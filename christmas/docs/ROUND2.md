# Round two (from 2026-12-24, afternoon)

**Done the same evening, relit and reviewed once.** What came of each wish:

| Wish | Now |
|---|---|
| A house to walk into | `ladder`: every room furnished, and the television shows what is being filmed |
| Silent stories | STORIES.md, all thirteen houses, inside and in the yards |
| Camcorder first | Default, full screen; zoom with its motor; date, gain, white balance, bulbs that keep their colour |
| Trees | Grown anew with crowns; three woodland maples, an oak, brush, brambles, weeds, logs |
| Cars | Real windows, cabins, mirrors on their feet; prints at the doors of those driven tonight |
| Closed windows | Cloth with folds, something on the sill, a slice of room |
| Things popping in | Everything dissolves in and out; far rooms keep the colours of near ones |
| What flies over | Eight deer and a sleigh, 104 m up, really there |
| Train horn | Longer, a touch louder |

Still open: whether it starts full screen or between bars; whether the girl's drawings of a snowman climbing a ladder to the moon stay (they hint at her father); his ears on every sound; whether the glitching wall he saw in `ladder` is gone.

## What Caden said after his first walk
- The interiors are "sick": more detail, more rooms. He wants to walk into one house, fully furnished. **Every house gets a silent story** (docs/STORIES.md).
- The camcorder becomes the way of seeing (full screen by default, bars on Shift+V). Keep making it more real. Zoom on the wheel, with its motor.
- More realistic than now. The state before is kept as tag `christmas-lowpoly-tape`; he likes that look too, so do not lose its warmth.
- Trees need work, the bare ones most. Cars need work: windows are a flat wall, mirrors float beside the body. Windows of houses one cannot look into are a flat wall behind glass.
- Things pop in far off, trees first, then houses. Rooms seen from afar look wrong.
- What flies over is flat and too close. The train horn is good: once or twice more, a touch louder.
- Go on adding creative things, round the houses and in them.

## How it is seen now, and what that allows
The picture is drawn at about 960x540 and goes through lens, chip and tape (720 samples a line, 480 lines, colour smeared, grain). It costs less than half of what it did, so there is room: **trees, cars, rooms and
yard things may have about twice today's triangles near by** (tell the parent the numbers). But the wheel zooms up to 12 times: a thing 30 m off can fill the picture. So shapes and light have to hold when looked at closely, and
flat tricks are found out. Judge your work through the tape as well as by eye: `QUERY="look=wide" scripts/four.sh OUT VIEW...`, and plain `scripts/four.sh OUT VIEW...`.

## Rules for all
- Read BRIEF.md (its rules hold), STORIES.md, PLAN.md (contracts), the traps in HANDOFF.md. Shared checkout: write only in what you own, never touch git, never start or stop the dev server on 5230.
- Scratch goes to `out/YOURNAME/`, with a LOG.md that would let somebody else go on. No links into `out/` from inside `out/`.
- Whatever writes `out/light` or `public/world` runs under `flock out/pack.lock`; heavy jobs through `~/.cache/vantage-agents/cpu` or `gpu`. Relight only what you must to judge; the parent does the full bake at the end.
- Commands should each finish in about a minute where possible.
- Only CC0 or public domain, credited in CREDITS.md by the parent: put name, author, URL and licence in your report. No brands, no copyrighted characters or tunes. Do the work yourself, start no other agents.
- Look at pictures all the time and judge like somebody who has never seen this and does not want to be kind. Compare with photographs of the real thing in your mind, and name what gives it away; fix that first.

## The house one can walk into: contract
- It is `ladder`. In its own axes (kit axes, front faces -y, middle of the front door at x 0): the main body is x -9.0..3.9, y 0..7.6, garage x 3.9..9.6. Floor at z 0.38, ceiling 2.44 above it.
- The inside is an asset of its own, `ladder_in`, same origin and axes as `ladder`, built by `tools/home/build.py` with the kit, `Asset("ladder_in", house=True)` so that it gets its own light pictures (near 2048). It holds
  everything within the outer walls: inside faces of the outer walls with holes that meet the windows and doors of `ladder`, partition walls, ceilings, floors, furniture, the open front door leaf. `near` only up to 90k triangles,
  and a `far` of about 6k that shows what the windows show.
- `ladder` itself keeps the outside, the window frames and glass, and has a real hole where the front door is; its own room and the boxes behind its curtains go, since `ladder_in` stands behind them.
- In the JSON: `solids` for walls and furniture as thin boxes (a body is 0.27 m in radius, so doorways and ways between furniture are at least 0.8 m), no solid over the whole house any more; and `floors`: [{poly: [[x,y],...], z, kind:
  "carpet"|"wood"|"lino"|"tile"|"concrete"|"snow"}], through `a.floor(poly, z, kind)`. Steps may rise at most 0.22 m at a time.
- `sounds`, `lamps` and `bulbs` as ever; they go off with the house's circuit.

## Who owns what
| Who | Files | Not |
|---|---|---|
| Trees | `tools/trees/`, `tools/houses/green.py` | |
| Cars | `tools/props/cars.py` | the rest of `tools/props/` |
| Rooms | `tools/rooms/`; in `tools/houses/`: `shell.py`, `thin.py`, and the calls of rooms, windows and `behind` in `homes.py` for every house but `ladder` | `ladder()` |
| Home | `tools/home/` (new), the function `ladder()` in `tools/houses/homes.py` | everything else there; it may import from `tools/rooms/` and report what it misses |
| Yards | `tools/props/` except `cars.py`; `tools/houses/extras.py`; wishes for placements to the parent as lines for `tools/plan.py` | |
| Sound | `src/audio/`, `tools/audio/`, `public/audio/`, `scripts/listen.mjs` | |
| Parent | `src/` else, `tools/plan.py`, `tools/kit/`, `tools/pack.py`, `tools/light/`, `docs/`, git | |

`homes.py` has two owners: edit it in small steps with exact replacements, never write the whole file from memory.
