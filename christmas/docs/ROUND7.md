# Round seven: what Caden saw on the walk of 2026-12-27 (Caden said go at 23:17)
Screenshots with words: `node scripts/feedback.mjs list all`. Said in chat, 22:55 to 23:30, with what reading the code gave:

| Said | Cause | State |
|---|---|---|
| Much flickers from afar, fine close by | depth of 24 bits with near 0.05: one step is 0.5 mm at 20 m, 2 mm at 40 m, 8 mm at 80 m; many layers lie closer. No TAA in the page. Cure to try: `reversedDepthBuffer: true` in main.ts (three 0.188 has it), then a check for layers that lie too close, since packing rounds places too (extent / 65535) | the depth buffer was NOT it: old and new differ in 10 to 58 pixels of 921,600 before six houses. The layers are: see 23:55 |
| Paint tins, blueprint | label 0.1 mm off the tin (`dashop.py` tin; like it `cothings.paint_tin`, `handtools.tin`); `track_plan` in `enliving.py` at y 0, flush with the wall | read in the code |
| Clock goes 11:58 to 12:00 | `stamp.ts` stands at 11:58 on purpose; write 11:59 | known |
| Some houses stay lit | the lights go in the power cut (`power.ts`), not at midnight. Meant to burn on: fires, candles, one small tree. Any other lamp is a mistake: walk all houses in the dark | which house: open |
| Voices louder, from where they are | `place.ts` places by left/right only (no front or back), and the camcorder's microphone (`audio/camcorder.ts`) brings both ears close together | read in the code |
| Little train sounds poor | the park's train and the engineer's share one short loop, `lap` | known |
| Where does the telephone ring | payphone in the park, in the power cut; stops at 4 m by design (`telephone.ts`). The other: `blue`, answering machine | known |
| Hammer, sleeve, puddle, record, vent smoke | `by_couple.toolbox`; `paliving.py` sleeve at (1.60, 1.42); `pagarage.py` "What drips off the cloth"; `paliving.deck` against SPIN; vent of `icicles` in `smoke.ts` | first three read, last two likely |
| Wire through walls, hooks at the shed, jackets, kitchen shadow and bowl | | not found yet |

## Decided by Caden, 2026-12-27, late
- Payphone: rings until one is right there; then a faint voice or an open line on the receiver.
- The doe's eyes (`eyes.ts`): out for now, perhaps back later.
- Voices: nearly all of them too quiet.
- Lights in the power cut: no house named; sometimes seemed to be one room lit in a house that was otherwise dark. Look room by room, in the lamps outside a house's own circuit.

## Breathing (`src/audio/body.ts`, `src/core/gait.ts`), wanted: real, changing, not always by the mouth
Now: ONE recording of a man breathing by the mouth, five breaths in and five out, for all efforts, sped up and filtered. Indoors and outdoors alike to the ear. Effort follows speed in 11 s and falls in 22 s.
Plan: nose at rest and nearly silent; nose in and mouth out when walking briskly; mouth, open and in step with the feet when running; a second, slow tiredness for long runs that takes a minute or more to go; cold outside (sharper, a sniff, a cough after hard running, a shiver when standing long), warm inside (a long breath out on coming in, then quiet); held for a moment when the lights go out or something is near. The fog before the lens follows the same breaths, two small puffs from the nose. Rare things by chance and never twice running.
The short "whistle, in and out by the lips": candidates in `out/v7/whistle` (`make.py`); suspect no. 1 is `squeak` in `steps.ts`, deep snow. Caden listens.

## Who does what
Restore point: `out/versions/v6-before-r7`. Nobody touches git. Rules: ROUND4.md "Rules", ROUND5.md "Rules", HOW-WE-WORK.md. Mend what Caden saw before anything new; no new rooms, no new stories this round. Two layers never closer than 1.5 mm, and nothing flush with a wall.
| Name | Files | Folder |
|---|---|---|
| sound | `src/audio/`, `src/core/gait.ts`, `src/world/breath.ts`, `tools/audio/` | `out/v7/sound` |
| ladder + engineer | `tools/home/`, `tools/engineer/`, their backs; the hung coats in `tools/candles/caspare.py` | `out/v7/engineer` |
| dark + paint tins | `tools/dark/`, `tin` in `tools/props/handtools.py`, its back | `out/v7/dark` |
| parent | page (`src/` but for the above), party, couple, icicles' vent, power cut, the check for layers, publishing order | `out/v7/parent` |
Feedback: each picture is `out/feedback/img/ID.png`. When a thing is on the page and looked at there, answer it: `node scripts/feedback.mjs reply ID fixed "what was done, plainly" AFTER.png`. Never answer `fixed` for what was not seen on the page.
The card is shared with Caden, who may walk at any time: before a bake or a film look at the last line with `"page"` in the newest `out/lag/*.jsonl`; if its trail moved in the last two minutes, wait. One browser at a time.

## Came in
- 23:20 parent: reversed depth buffer (`?olddepth` is the old one), clock 11:59, the squeak in deep snow gone, the doe's eyes no longer in the scene (`eyes.ts` is kept). Type-checked, not yet seen on the page.
- 23:35 the wire: `bare_bulb` in `ladder` (`tools/home/film.py`); `tube` in kit.py divided 0 by 0 where a bar turned square into its own side, and the ring went to the house's origin. Mended in kit.py; only `ladder_in` had it. The jackets hang in `candles`.
- 23:55 the flicker: standing still, houses hold; what moved was snow and grain. `tools/layers.py` (new) finds what lies nearer than 0.6 mm upon something larger: about 3,100 places in eight houses, the blueprint at 0.00. Packing rounds points by up to 0.25 mm, so these fight. `pack.py` now lifts them to 1 mm by itself. Left: the woven carpet in the party's garage. Not yet seen on the page.
- Party (building): record player was mirrored about its middle (7 cm), sleeve now leans on the cabinet, fork went through the egg bowl, puddle is wet concrete. The dark wedge by the casserole: cause open.
- Smoke: furnace pipes of `icicles`, `party`, `den` smoked 1 to 12 m from where they stand; put right in `smoke.ts`.
- Couple: toolbox on the snow with its tools lying in it (`by_couple.py`, not built yet); the floating hooks are the 19 light clips on the eave (likely, not compared with the picture yet).
- 28 Dec 00:35 **sound: done, not heard by a person** (`out/v7/sound/LOG.md`): voices front and back, `lungs.ts`, two trains, payphone. Its patches to optics.ts and film.ts are in. 43,745 of 50,000 credits. Weak: nose fog hardly shows; the street's snow sounds like rain to the listening model.
- The hooks at the shed (`workshop` in kerb.py, on the grandmother's lot): the pegs of the tool board stood in the doorway. Mended. NOT the couple's clips.
- The wedge on the party's counter: `in_sight` in tools/light/house.py took a triangle half under a cloth for hidden and gave it blocks of dark; larger ones get 4,000 tries now. Party is being lit anew; other houses get it at their next light.
- `mark()` and lifted shapes, stray packs: see HOW-WE-WORK "Learnt" of 28 Dec.
- **01:05, all of Caden's pictures are answered**: eleven fixed and seen on the page, the doe later. dark, ladder, candles, engineer, party published. Builders have ended (reports in their LOG.md). Next round: fresh agents.
- The wedge, truly: `sides` took a worktop under a cloth, over an empty cupboard, for a face laid the wrong way round and lit it from inside the cupboard. Now a face that has open room before it and can be seen from there is never turned (`looks_out`). In the party 4,141 of 22,735 faces had been wrong. The others are lit anew by `out/v7/parent/relight.sh` (waits while Caden walks).
- Lit in the power cut (`EVAL='vantage.cut(13)' node scripts/shoot.mjs`, all houses front and back, `out/v7/parent/cut`): only fires and candles. One candle each in `blue` and `grandmother` was three times the others and lit a window like a lamp; now 0.022.
- Open: carpet between the drifts at `dark`'s door reads as little firs; the window on the hill nearly white; blotches on the baby's ceiling in `ladder` (look again after the relight); nose fog hardly shows; `candles` not timed; `body.mjs` after these publishes; the lag cap not yet walked by Caden; rug in the party's garage (layers).
- 28 Dec 01:55 all eight walk-in houses lit anew. **The reversed depth buffer is out again** (`?newdepth` tries it): it changed next to nothing in the picture and brought late frames of 0.2 to 1.4 s after V. Open and older than this round: the page stands still for about 2 s some seconds after it appears, while the houses still arrive (whatever key comes first; also in `v6-before-r7`, and 1.9 s in Caden's own log).

