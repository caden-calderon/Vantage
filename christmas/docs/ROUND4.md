# Round four: everything in its place (from 2026-12-25, 1:30; Caden walked v3 and wrote down what is wrong)

He likes where it is going ("we have been cooking"). This round is about **consistency and logic**: nothing stands in anything else, nothing floats, everything could be used by a person, and the insides get more real and more detailed.
State before it: `out/versions/v3-first` (do not touch).

## What he found, and what is behind it
| What he said | Where | Cause as far as known |
|---|---|---|
| "Most cars' insides are broken and have like a block in them" | all cars, wagon on `engineer`'s, `icicles`', `ladder`'s drive | through the side windows seats read as dark hexagonal blocks, half of them missing, the rest of the cabin is not there: one sees the snow through it |
| "The roof is not connected" | `engineer`, garage gable; look at every gable | the overhang has no underside: sky between wall and edge board |
| "This boot is broken" | `party_step`: the one lying on its side, and all boots are eight-sided tubes | three tubes and a sole through each other |
| "Can't even open the fridge, the counter is blocking it" | grandmother's kitchen: `across` x -2.15..-0.97 stands before `fridge` at the west wall | layout |
| "Apron is merged with the wall" | same | |
| "Pillow is morphed with the blanket" | her bedroom | |
| "Photos are broken on the wall. More unique ones, fewer repeats" | staircase in her hall: a second wall sheet covers half the frames; 28 photographs for a hundred frames | |
| "Cardboard weirdly morphed with the trash, should be leaning on it" | `trash_bags` on `den`'s kerb | |
| "Zooming in on Santa reveals his flaws, and the red nose floats" | `sky.py`, `omen.ts` | the nose's light does not follow the gallop |
| "The steam looks fake" | `smoke.ts` | |
| "My body is big, I get stuck too easily indoors" | walker, solids | radius 0.27, speed cut on each axis apart |
| "The forest a bit deeper; midway I see the neighborhood on both sides" | tile of 256 x 224 | parent |
| "Lots of small things like this all around, you will hopefully find more" | everywhere | **your job** |
| "Continue to work on interiors and the objects in them, more real and detailed" | everywhere indoors | **your job** |

## Who does what
Nobody writes outside their own files; whoever needs something elsewhere says so in the report. Only the parent uses git, publishes, bakes, packs, and touches `docs/`, `src/` (but for *sky*), `tools/kit/` (but for *pictures*), `tools/light/`, `tools/plan.py`, `tools/pack.py`.
| Name | Files | Own folder |
|---|---|---|
| cars | `tools/props/car*.py`, `cars.py` | `out/v4/cars` |
| shells | `tools/houses/` | `out/v4/shells` |
| gran-day | `gkitchen`, `gdining`, `gliving`, `gfit`, `gtree`, `gplan` | `out/v4/gran_day` |
| gran-night | `ghall`, `gstairs`, `gwalls`, `gbedroom`, `gsewing`, `gbath` | `out/v4/gran_night` |
| ladder-day | `tools/home/`: `living`, `kitchen`, `hall`, `walls`, `layout`, `small` | `out/v4/ladder_day` |
| ladder-night | `tools/home/`: `girl`, `baby`, `bath`, `parents` | `out/v4/ladder_night` |
| rooms | `tools/rooms/` (what one sees through the windows of the other eleven) | `out/v4/rooms` |
| props | `tools/props/` but for cars and sky | `out/v4/props` |
| sky | `tools/props/sky.py`, `src/world/omen.ts`, `src/world/smoke.ts` | `out/v4/sky` |
| pictures | `tools/kit/prints.py`, `textures.py`, new lines at the end of `palette.py`, `out/assets/textures/` | `out/v4/pictures` |

`things.py`, `small.py`, `living.py` and others are imported by several: keep the names and arguments others use (grep before changing one), and mind that a change shows in their rooms too.

## Rules
Those of BRIEF.md, ROUND2.md ("Rules for all"), ROOMS.md and ROUND3.md ("What builders have that is new") hold. New:
1. **The clash list.** `CLASH=1` before any `build.py` writes `clash_NAME.txt` beside what it builds: what stands in what, how deep, where, and what touches nothing (tools/kit/clash.py says how to read it). Go through all of it
   that is yours. A stem in its door is right; a pillow in a blanket is not. When you are done everything still on it is there on purpose. It does not see everything: look as well.
2. **Could a person use it?** Doors, drawers, ovens and refrigerators have room to open; chairs can be pulled out; a tap is over its basin; switches are beside doors; a lamp has a flex that goes to a socket; what hangs hangs from
   something; what leans touches at two places and would stay there; what is soft gives way under what lies on it, and has weight. Cloth lies ON things: `tools/kit/drape.py`.
3. **Room for a body.** It is getting narrower (0.27 to 0.18 m) and will slide along things, but ways stay 0.9 m wide where a room allows it. Solids follow the thing's own foot, never larger; nothing solid for what is under 0.45 m or
   thinner than a hand; tuck chairs in.
4. **More real.** The first look decides: silhouette, then rounded edges, contact, material, wear. Take the five weakest things in each room and make them anew instead of adding ten more. A tube with eight sides seen from 1 m is broken: 12 to
   20 sides for what is round and near. Budget: up to a third more triangles than v3 for each room, prop or car.
5. **Look as he does:** at eye height, from where one can stand, through the camcorder zoomed in (it magnifies twelve times), and from the odd side: from below, behind, along the wall. The page as it is now can be looked at by anybody:
   `QUERY="look=wide" scripts/four.sh out/v4/YOU/page VIEW ...`, views as `HOUSE:x,z,turn,pitch` (a lot's own metres; it waits for the card).
6. **Time.** Run what does not depend on each other side by side, keep any single command under about a minute, build only your part (`--only`), into your own folder (`HOME_OUT`, `GRAN_OUT`, `PROPS_OUT`, `HOUSES_OUT`). blender.sh lets six run at
   once over everybody and waits otherwise. Delete nothing you did not make.
7. Keep `LOG.md` in your folder as you go (what is done, what is next, what you learnt), so that somebody else could go on from it. When finished, `uvx ruff check` clean, build what is yours into `out/kit` only if you own the whole asset
   (cars, props, shells); insides are published by the parent.
8. No people are ever seen; no brands; nothing written says the story out loud. Machine text, code and comments in the style of what is there.

9. **Speed** (Caden, 2:10): about 10 ms a frame on the T550 at 1680x945 through the tape is fine, 60 a second must hold. So there is some room: spend it on what one stands close to.

**Report,** at most 40 lines: what was wrong and is fixed (his points first), what you found yourself, what was made anew, triangles before and after, best sheets (paths), what is still weak, what you need from others.

## Second wave (Caden, 2:25, going to bed: "you are in charge ... any fire ideas, details or things you want to add")
- **Santa** calls "ho, ho, ho", far off (sound). **The power** goes by itself once or twice in a visit, only while one is outside among the houses (`src/world/outage.ts`, `?cut=20` to try). Unlit bulbs show their own paint, not white.
- **A small lit tree** in the heart of the woods, plugged into nothing, that stays on in the power cut.
- **Upstairs at the grandmother's:** the ribbon is gone from the stairs; two rooms under the roof that she keeps ready. `floors.ts`, `obstacles.ts` and `walker.ts` know floors over one another now: `Asset.upper = 0.48 + 2.70` before building, and what is built in a frame from there on up stops only who is up there.
- **`blue` can be walked into**, the third: a quiet man, one plate and two settings.
- **Trees and bushes** within reach (trees).

## What became of it (December 25, before dawn)
- **His list:** cars rebuilt from within, with trays and seats one can look past; every gable's overhang closed; boots made anew; the grandmother's kitchen laid out again (`docs/GRAN.md`); apron, pillows, cardboard; 66 photographs in her hall, none twice; Santa's harness, faces and the nose that goes with the head; steam that rises, turns and thins.
- **The body** is 0.27 m wide out of doors and 0.17 indoors, slides along what it touches and steps aside for corners: from 0.26 m a second and 40 stops in 100 m to 1.3 m a second and none (`scripts/body.mjs`).
- **The woods:** the tile is 320 x 288 m; in the middle it snows so thickly that neither side is seen. A little lit tree on nobody's mains, and prints that are not one's own.
- **Three houses** to walk into, one with an upstairs. Fires that burn on their own in a power cut.
- **By itself:** the power goes once or twice in a visit. Santa calls. When he has been, a church bell far off strikes twelve and the date on the tape, which has stood at 11:58 since 1996, turns to the 25th and runs; the cookies in `ladder` are eaten, a present more lies there, and three parcels lie by the little tree.
- **Fresh eyes:** Neon went through 137 pictures as a set dresser (`out/v4/review/neon/`); about half of what it found was true and is mended. `scripts/survey.py` takes them again.
