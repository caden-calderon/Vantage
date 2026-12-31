# Round five: his third walk, and doors that open (from 2026-12-27, 0:00; Caden walked v4.1)

What he said: "the new things are sick", the grandmother's house is great, blue is good; "each house is truly unique ... you can feel the silent story, and who they kinda are". Keep that up. **The goal by the end: every house can be walked into, all of them of that quality.**
Three of thirteen can be now: `ladder`, `grandmother`, `blue`. State before this round: tag `christmas-v4.1`, and `out/versions/v4` (built shapes, light, plan; do not touch).

## What he found, and where it is
| What he said | Where | Who |
|---|---|---|
| "Walking up and down stairs: the movement looks weird, not realistic" | `src/core/walker.ts` (`see`: each step is one push), `gait.ts` (`slope` is read off single treads and swells bob and nod) | parent |
| "I can kinda morph my head through the roof if I rub up against it, also doors or corners" | eyes go up to 5 cm aside and 11 cm ahead of the body, which is 0.17 indoors; nothing stops the eyes; low eaves and slopes stop nobody | parent; low eaves: shells |
| "I'm in the dark too long after Santa passes overhead" | `src/world/power.ts`: he comes at 7.5 s and is gone at 31.5 s, houses come back from 21 s on, the street lamps not until 100 s | parent |
| "What is this? Not sure I like it, might remove it" | `manhole` on the road, `tools/plan.py`: thawed rim and steam | parent: taken out |
| "What's the point of this light?" | `engineer_signal`, a railway signal in the lawn of the man with the model railways. Nothing tells one so | the engineer's house will |
| Camcorder's cord sinks into the carpet halfway, plugs look poor | `ladder`, living room, `living.py` line 704 ff. | ladder-day |
| "Morphed towel or something" hanging through the drawer's front | `ladder`, parents' dresser, `parents.py` | ladder-night |
| "Shoes look bad" | `ladder`, the nurse's white shoes on newspaper, `parents.py` `shoe` | ladder-night |
| "This house needs work for sure" | `ladder`, the first house built and by now the weakest | ladder-day, ladder-night |
| "Lights on the wreath are floating, not connected to anything" | `tools/houses/green.py` `wreath` (and `garland`, bushes; `tools/rooms/trees.py`) | shells |
| "Santa's ho ho ho needs to be better" | `tools/audio/cut.py` `calling`, `src/audio/far.ts` | sound |
| "One of the teddy bears looked low poly, no good curves. Decent amount of objects like that" | `things.bear`, `girl.teddy`, `sills.bear`, rabbits; every round thing with 5 to 12 sides that one can come close to | soft |

## Who does what
Nobody writes outside their own files; whoever needs something elsewhere says so in the report. Only the parent uses git, publishes, bakes, packs, and touches `docs/`, `src/` (but for *sound*), `tools/kit/` (but for *soft*'s new file), `tools/light/`, `tools/plan.py`, `tools/pack.py`.
| Name | Files | Own folder |
|---|---|---|
| ladder-day | `tools/home/`: `living`, `kitchen`, `hall`, `walls`, `layout`, `small`, `wear` | `out/v5/ladder_day` |
| ladder-night | `tools/home/`: `girl`, `baby`, `bath`, `parents`, `forms` | `out/v5/ladder_night` |
| soft | new `tools/kit/plush.py`; `tools/rooms/`; `tools/gran/gready.py` for its toys | `out/v5/soft` |
| shells | `tools/houses/` but for `homes.py`'s `engineer`, `couple`, `dark`; `tools/rooms/trees.py` for its wreath | `out/v5/shells` |
| sound | `src/audio/`, `tools/audio/`, `public/audio/` | `out/v5/sound` |
| engineer | new `tools/engineer/`; `engineer()` in `tools/houses/homes.py` | `out/v5/engineer` |
| couple | new `tools/couple/`; `couple()` in `homes.py` | `out/v5/couple` |
| dark | new `tools/dark/`; `dark()` in `homes.py` | `out/v5/dark` |

## Rules
Those of BRIEF.md, ROUND2.md ("Rules for all"), ROOMS.md, ROUND3.md ("What builders have that is new") and **ROUND4.md ("Rules", 1 to 9)** hold. Besides:
1. **Nothing sinks, nothing pokes through.** A cord, a cloth, a sheet of paper lies ON the floor with its whole length: its middle at radius plus 2 mm, also between the points of a curve (a curve dips below the points it goes through). Whatever hangs over an edge goes over it, not through it.
2. **No corners on what is round.** One can stand 25 cm away and zoom in twelve times. Near things: 16 to 24 sides for what is as large as a hand or larger, 10 to 12 for a finger's size, smooth normals, outlines that swell and draw in instead of balls and cones put together. Pay for it with what nobody can get close to.
3. **What gives light hangs on something.** Every bulb has its socket on a wire, every wire goes along what it is wound round and on to a plug.
4. **Each house is somebody.** Who lives there, from STORIES.md, decides every object. If a thing could stand in any of the other houses just as well, choose another or make it theirs.
5. **The machine:** Caden is at it. Everything heavier than a grep goes through `~/.cache/vantage-agents/cpu`, pictures from the page through `~/.cache/vantage-agents/gpu`. He gave all 16 threads (the wrapper knows). Eight of you share it: one Blender or one look at a time each, small previews, every single command under about a minute.
6. **LOG.md** in your folder as you go: done, next, learnt. Somebody else must be able to go on from it.
7. Look at every single thing you make, up close and from the odd side, before you call it done. Say in the report what you have not looked at.

**Report,** at most 40 lines: his points first, what you found yourself, what was made anew, triangles before and after, best sheets (paths), what is weak, what you need from others.

## A new house to walk into
`tools/blue/` is the pattern (plan in numbers, walls, fittings, build, look, reach, draw), `out/v4/blue/BLUE.md` how a house is thought through before it is built, `tools/gran/` how stairs and an upper floor are done. Names of modules start with letters of their own, since all lie on one path:
`tools/engineer/en*.py`, `tools/couple/co*.py`, `tools/dark/da*.py`; the build script is `tools/HOUSE/build_HOUSE.py`, writes the asset `HOUSE_in` and heeds `HOUSE_OUT`, `--only`, `--shell`. `tools/home/publish.sh HOUSE` finds it by that name.
1. Write the house down first (`out/v5/HOUSE/HOUSE.md`): plan with sizes within the shell that stands, who they are, what lies where and why, one thing half done in each room, light. The windows, the front door and the rooms one sees through the panes today stay where they are, as far as one can tell from outside.
2. The shell in `homes.py`: the front door stands open, as at `blue`; the hole for the floor, solids as walls and no longer as one box, the painted rooms behind those windows go. Nobody else's function changes.
3. Walls, floors, doors, fittings, then room by room. Ways 0.9 m, `reach` proves that every room can be reached.
4. The ground floor is walkable all through. An upper floor only if the ground floor is finished and as good as `grandmother`; otherwise a door that is shut or a stair with a reason why not, and say so.
5. Budget: up to 260,000 triangles near, a crate and light of 6 MB together.

## Done by the parent (2026-12-27, 0:10)
- **Stairs** (`src/core/footing.ts`, `gait.ts`, `walker.ts`): the treads are read as a slope, one foot to a tread, slower down than before. Up her stairs 13 landings instead of 7; jolts at the 95th percentile from 100 to 3 m/s2. Pictures of it: `node out/v5/parent/climb.mjs`.
- **Heads** (`tools/headroom.py`, `src/world/headroom.ts`): the pack works out from the shapes how near a face is to anything, for every house, inside, outside and upstairs; 80 KB for all. New houses get it by themselves. Check: `node scripts/heads.mjs && uv run tools/heads.py`; `scripts/body.mjs` says that nobody gets stuck by it.
- **The dark** after a cut: a telephone holds the street for 17 s at most (it was up to 100), houses come back closer together, street lamps after 6 + 26 s (16 + 55).
- **The manhole** is out of the plan.
- **Insides come later** (`Christmas.furnish`): the page opens with the street, then fetches the insides, nearest house first. So thirteen of them do not make it slower to open.

**Caden, 2026-12-27:** a bigger download is fine (all thirteen houses: about 190 MB). What counts is 60 frames a second, always, and that no browser dies of memory; a slightly longer load is worth it.

## Pictures made by a machine, and judging them
Moved to ../../docs/HOW-WE-WORK.md (from the repo's root: `docs/HOW-WE-WORK.md`), parts 2 and 3. `scripts/imagine.sh` is the command.

## Came in
- **sound** (0:15): Santa's voice made anew, stairs, houses read off their floors. Caden has the clips; his choice is open.
- **ladder-day** (0:40): cord, plugs, recliner, kitchen, hall. 239,000 triangles for its rooms, about 313,000 with the night rooms: published together with ladder-night, then measured at the T550; the shared tree, lamps and wreath are being trimmed by their owners. `carton` was inside out: rebuild `grandmother` too. Look at `blue` and `grandmother` once built with the new `small.py`.
- **soft** (0:55): plush animals with a fur material of their own (`plush` in the palette), tree, cushions, chairs, the shed's tools (42,000 triangles, 3 to 5 ms a frame before it: fine). On the page. The newspaper in the shed read as a grid: real printed pages now.
- **ladder-night** (1:00): drawer, shoes, every room; 200,000 triangles, the whole house 439,000. Being published. Left: scissors' handles, the rocker's arms, tub 3.7 mm off.
- **shells** (1:03): wreaths, sockets and wires, ten fittings on ten houses. Being lit. `his_5.png` was upstairs at `grandmother`, under the back slope: `headroom.py` keeps heads out of it, `LOWEST` in `gup.py` can stay. Left: wires on the indoor trees of painted rooms (`out/v5/shells/hangs_after.txt`); strings of `engineer`, `couple` and `dark` need leads to outlets (`mains`, `feed`, `down` in lights.py) and `catch` from fittings.py for their storm doors.
- **ladder on the page** (1:35): 439,000 triangles, 4.0 to 5.0 ms a frame at 1680x945 on the T550, in the living room, the hall and from the street. A body stuck between the parents' door and the dresser: solid put in.
- **dark** (1:20): built, being lit. Flowers that glow while the lamp is out: `Moving.glow` in moving.ts. To check on the page: the bedroom's darkness, doorways of 0.72 m, sheets 3.6 mm off; then sounds (timer, tap, shop bell).
- **couple** (1:28): built, queued. To do: `prints/scan.png` into prints.py, `called: clock` in open.ts, the log on the television that runs out like a tape.

## Where detail goes
Moved to `docs/HOW-WE-WORK.md` at the repo's root, part 1.

- **cloth** (1:40): grandmother 275,000 and blue 184,000 triangles, both accepted; `corners.py` no longer counts mitred mouldings. To be published after `couple`.
- **The camcorder's lamp** (Caden, 1:35: "maybe we give the camera a light or something, like I click on a flash light"): key L, off by default. `torchAt` in light.ts, on walls, ground, trees, flakes and moving things; it sits at the lens, so it needs no shadows. The glowing flowers in `dark` drink it. Candles were ruled out there: somebody would have to have lit them.
- Indoors the lens opens further in the dark (`home` in optics.ts), and `dark_in` gets four times what comes in from outside: to be made permanent in pack.py.
- **Walking test** (1:50): all five houses with four seeds, 0.7 hangs in 100 m at worst (`dark`, once). The couple's hall was never at fault: `body.mjs` took a waypoint for reached through the wall, and then pushed against it. It now asks whether anything is between.
- **`dark` had no sound of its own indoors**: its front doorway is laid with a drift, and `floors.ts` looked for a floor there. Fixed; and `src/audio/vacant.ts` has the lamp's timer (ticks, clacks when the bulb goes) and the tap. The shop bell is left out: it would be something to wait for.
- **Pictures:** `prints2` and `wares2` are full. `prints3` belongs to `candles` (with a half cell for the couple's `scan`), `wares3` to `party`. The couple's log that runs out like a tape is left out, for the same reason as the bell.
- **grandmother and blue on the page** (2:03): looked at in three views each, walking test clean. World now 154 MB.

## The night of 2026-12-27 (he sleeps from 2:05, reviews in the morning)
No further houses. Perfect what there is: eight houses (`ladder`, `grandmother`, `blue`, `couple`, `dark`, `engineer`, `party`, `candles`), their back yards, what stands out of doors. Image generation is not rationed. Restore point: `out/versions/v5-0210`.
| Agent | Files | Folder |
|---|---|---|
| engineer, party, candles | their houses and back yards | `out/v5/HOUSE` |
| backs | `tools/backs` | `out/v5/backs` |
| fronts | `tools/props`, porches of the other houses, cleared walks; `src/world/prints.ts`, `tracks.ts` | `out/v5/fronts` |
| ladder-eyes | `tools/home` | `out/v5/ladder_eyes` |
| sound | `src/audio`, `tools/audio` | `out/v5/sound` |
| parent | the page, `pack.py`, the kit | `out/v5/parent` |

- **What answers to a visitor** (2:15): `src/world/deeds.ts`, `Asset.deed`, `Asset.piece`, docs/DEEDS.md. Tried on the page: things swing and vanish, normals turn with them, solids and head room follow.
- **engineer** (2:30): first report; being published. The train runs by itself: `src/world/rail.ts`, two closed runs from `engineer_in.json`, built with `--no-trains`, its cars by `tools/engineer/entrain.py`. Goes on with a visitor's ten minutes, the garden, a sheet `snaps6` of its own.
- **backs** (2:20): `ladder` and `grandmother` in; `blue` built; then `couple`, `dark`, and the back doors of four houses (hole, stoop, leaf), which it publishes itself. `ladder`'s back door is open in the shell.
- **vite.config.ts**: no reloading by itself any more. Agents' edits broke off films in the middle, and would have broken off a walk.
- **Publishing is quicker** (3:15): `publish.sh` and `bake.sh` hold the pack's lock only while they pack, and go before what is only tried; `things.py` works out only what is new, has changed or stands elsewhere (its files are named by place, no longer by number; `--all` after `air.py`). `pack.py` always packs the materials, and a material without its picture yet no longer breaks the page.
- **3:05 to 4:10** everybody stood still: the usage limit. Since then without subagents, each with the order: whole and published first, polish after. The engineer's agent rests until the others are done.
- **sound** (4:35): party's tune by rooms, flash, bookcase, train, harp, yards. Clips in `out/v5/sound/clips`. No person has heard it yet. Left: her clock in the party's telephone, small sounds, a walk by ear through all eight.
- **fronts** (5:05): cleared walks at twelve houses, snowmen and fort anew, 36 round things, paper-bag candles at `dinner`, reflectors, tracks of a cat and a doe. +0.3 to +0.5 ms. Left: a tear in a scarf; the lamp on the reflectors not looked at.
- **party, candles** (4:40): first publish, walkable, no hangs. Second round under way: the secret room darker, the party fuller.
- **eyes** (`src/world/eyes.ts`): a doe among the trees behind the houses, found only by the visitor's lamp, gone when one comes near.
- **ladder** (5:24): the girl's film runs through the whole house now (`tools/home/film.py`): TONIGHT opposite the front door, blue drops, the clay man's three places, the ninth sheet that is drawn when one stands on the cross. 453,000 triangles.
- **backs** (5:45): four ways out more, all five yards mended after a look on tape; relit with ground and air (5:53).
- A clock in the grandmother's kitchen had its hands turned to the wall; two pockets behind open leaves (`blue`, `dark`) are filled.
- **visitor** (6:28): a stranger who had read nothing filmed all eight, their yards, the street: 188 views, `out/v5/visitor/REPORT.md`. Understood six of eight at sight; what stayed hidden: that she is gone (`blue`), that he painted the cards for her (`dark`), the attendance (`candles`), the fourteenth chair (`party`). 25 faults, given back to the builders, on the page by 8:00. Restore point before that: `out/versions/v5-0630`.
- **Last state of the night** (8:10): party relit (clean bricks, fainter specks), the dark garage's street lamp raised so that the cups and his portrait can be read without the camcorder's lamp, everything out of doors relit. 191.5 MB. Visitor test with the card to itself: median 16.7 ms, p95 16.8, p99 33, worst 67, no errors. Restore point: `out/versions/v5-0810`.
- **Walking test, mended twice**: `body.mjs` planned ways through ceilings (asked without a height, the floor above answers) and dropped a waypoint before it could see the next. All eight houses, ten seeds, 12.2 km: one short hang (`candles`, at -1.0,1.5), no trip failed.
- **Weak, and known:** the parents' door in `ladder` glows orange beside its lamp; `party` has 563,000 triangles; the harp yard's story and the floor's drops in `blue` are easily missed; the engineer's trestle is nearly black; the lower pigeonholes in `candles` are dark; the power cut in the secret room was never filmed; nobody has heard the sounds, and Neon finds footsteps indoors too loud and close; no shop bell or storm door in `dark`. Seven style warnings from ruff.
