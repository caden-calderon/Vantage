# Where the neighborhood stands

Christmas Eve in a 90s/2000s suburb, walked alone. Started 2026-12-24 at 1:00, on branch `christmas`; `main` holds round one. ROUND2.md says what came of his first walk, STORIES.md who lives in which house. BRIEF.md says what it is and what Caden decided, PLAN.md how the
parts fit together, README.md how to run, build and look.

## What Caden has decided (2026-12-24)
- Old incandescent colours are the point. 80% cozy, 20% uneasy. Deep blue night with a few orange lamps. Oval road, houses outside only, a park within, woods that lead back in.
- Odd things: the power cut, and something overhead that never gets clear. **The house that keeps coming back changed waits until he says so.**
- The camcorder is how one sees, by default; whether full screen or between bars is still open. It should keep getting more real.
- Every house has a silent story. One of them (`ladder`) can be walked into; more may follow.
- Everything reviewed by fresh eyes; Claude leads on design and speed, Neon gives second opinions.

## Map of the page
| Part | Where |
|---|---|
| Order of passes | `src/world/index.ts` |
| Files from the pack; three light numbers apart: electric rgb, sodium, sky | `data.ts`, `crate.ts` |
| Light in the air (one 3D picture), the night sky | `light.ts` |
| Mains: who is up, in what colour; the cut and the return | `power.ts` |
| Ground, ice, prints and tyres, whose tracks they are | `ground.ts`, `prints.ts`, `boots.ts`, `tracks.ts` |
| Houses, yards, window glass; trees; what moves; bulbs and their streaks in the ice; smoke | `solids.ts`, `trees.ts`, `moving.ts`, `bulbs.ts`, `smoke.ts` |
| Haze, far snow, flakes | `haze.ts`, `weather.ts`, `snow.ts`, `flurry.ts` |
| What passes over | `omen.ts` |
| Eyes; the camcorder; exposure, breath | `lens.ts`, `camcorder.ts`, `optics.ts`, `breath.ts` |
| Where a body cannot go | `obstacles.ts` |
| Floors indoors; the zoom; the date on the tape | `floors.ts`, `zoom.ts`, `stamp.ts` |
| Films and photographs | `src/core/film.ts`, `src/audio/film.ts`, `scripts/film.mjs`, `scripts/cut.mjs`, `film/` |
| Sound | `src/audio/`; who hears what in which house: `stories.ts` |

## The little stories
Prints lead to the ladder and none lead away. Someone came down the couple's walk, looked at the street and went in. One line of prints comes out of the trees behind the blue house and ends at the swing
that is still moving. Another stops in the middle of the grandmother's lawn beside a paperboy's bag. A child's red bicycle stands under a tarp at the den house. The dark house has its papers piled up.
The snowman in the park looks at the houses.

## Speed (T550, 1680x945, walking, at a fixed 1650 MHz)
Through the camcorder, as it is seen by default, 3.7 ms on the street and 3.4 in the woods, 5.5 at the 95th percentile. By eye 7.2 and 8.0, 9.6 and up to 13.8. A frame at 60 a second has 16.7.
26 seconds of walking with every key, zoom, flyover and power cut among them: 1,559 frames, the longest 33 ms. 675 MB on the card, 88 MB in `public/world`. Measure with `scripts/bench.mjs time` on built pages, one view at a time, and give it
the same build twice when in doubt: now and then one of its two slots shows a tail of 20 ms that belongs to the measuring and to neither build.

## What blind reviewers said
Eight rounds by new Opus agents and by Neon, who saw only pictures (`out/review/`, not in git). Marks out of 10 hardly move from round to round (last: light 4.5 to 6, snow 3.5 to 4, period 7.5 to 8, emotion 7), so ask for pairs instead:
the same views before and after, shuffled (`out/review/ask_ab.txt`). On December 24 the evening's version beat the morning's as a photograph in ten pairs of ten for Opus and nine of ten for Neon.
Always praised: the street lamps, the blue night, rooms behind glass, the emptiness. Always last: snow on plants from less than 3 m.

Round two, ninth review (evening of December 24): against round one, Opus took the new version in ten pairs of ten, Neon in six; Neon's four went to milky car windows, a railway signal beside a car, a television without picture and streamers.
All but the streamers were changed after that. Through the tape both found lamplit snow too brown, flakes too hard and bulbs too white; that was changed as well and nobody new has looked since.

## Weak spots
1. Nobody has listened to any of it: levels and character of every sound were judged by numbers and spectrograms.
2. Snow on boughs and bushes within 3 m is still somewhat flat and lumpy; the bushes were not touched in round two.
3. The buried car meets the snow in a hard edge and reads as a grey dome from far off.
4. Open lawns are smooth over large stretches; snow angels look a little stamped.
5. Small things indoors have coarse light (30 to 50 texels a metre); a second picture for rooms would mend it. There is no clear material: glasses and bath water are not.
6. The fire is a cut-out, and televisions flicker on what is in their room only.
7. Most big trees lose their snow where they go over to their farthest version, about 60 m off.
8. The nativity's faces are simple from 1.5 m.

## What could come next
First of all what Caden marks after his walk. Then the weak spots above; a second house to walk into (ROOMS.md); the recurring house, once he says the scene itself is good.

## Traps already paid for
- The ground is one sheet and runs through houses. A room lower than the snow outside needs a hole (`SUNKEN` in plan.py): deep, so that its edge falls inside the wall, and starting well behind the wall's face.
- Something laid on the road at the snow's own height comes out blotched: the snow's unevenness stands through it. Lift it 3 to 4 cm.
- New things go into plan.py after what is there, with a random generator of their own, or every tree moves.
- The camcorder's white balance turns a lamp's yellow out of the picture and blue snow teal. What is dim may not lean to green (`record` in camcorder.ts), and gain takes colour away.
- three takes only functions in `wgslFn`: constants and structs go in a `wgsl()` node handed over as an include.
- Pictures have their top row first and v runs up: the packer turns the light coordinates over.
- Light belongs to one shape. The packer compares stamps and names whatever is out of date ("stand-ins" at its end). Changing only tints or textures keeps the light good.
- Every picture laid over the ground repeats over 256 x 224 m, and so must everything that depends on place. Flake boxes and far sheets divide both.
- Do not send a picture to the card every frame while a bake runs: the power cut stood still for half a second at a time.
- A thing and a house may not have the same name: both are files in `out/kit`.
- Never name a shell function after a program it calls.
- What a bulb shows and what it throws are two numbers (`SHOWN` in bulbs.ts, `LUMENS` in palette.py). At its true brightness its bloom swallowed the tree it hung in; walls lit by it at full strength read as neon tube.
- Colour of old bulbs: glass a little impure, a warm heart, a halo of its own colour. Pure red, green and blue, or colour that sits on the wall and not in the bulb, reads as LED at once.
- Needles must be cut out finer than their colour is read (`sprigAt`), or boughs turn to paddles a few steps off.
- Snow on houses and trees: its tint's blue is not colour but the distance from its rim; the page crumbles it there (`crumbles`). Snow on props does not have that.
- `out/kit` and `out/light` are not in git and take about half an hour to make again: `out/assets` (free textures and models, see docs/research/assets.md) has to be fetched first.
- `discard` throws all four samples of a pixel. Whatever is cut out of a picture goes through `cover.ts`, where each sample answers for itself; the sample mask is an output three does not know of. It was the largest gain of all, and nearly free.
- Noise decides how a thing breaks. Snow crumbled by a picture of needles tears like paper; by the height of loose snow it breaks round.
- A lump of snow can be inside out and still show something: its lit far wall. Every sill was, for a day. `out/kit` normals can be checked for it.
- Clip a colour by its brightest channel, never channel by channel: snow under a warm lamp turned green.
- Shadow rays do not pass curtains. Drawn windows have a lamp of kind `window` outside, meant for ground and air only.
- Eyes adapt, so a bulb of fixed brightness sinks into a bright wall: `keen()` holds it above.
- Keep links and scratch files out of vite's sight: it followed a loop under `out/` until it ran out of memory.
- What dissolves does so by a pattern fixed to the pixels, and at 4K it shows as hatching. Photographs move the grid by whole pixels from pass to pass and move it back (`still` in film.ts).
