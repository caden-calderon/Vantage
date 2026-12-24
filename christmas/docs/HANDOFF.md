# Where the neighborhood stands

Christmas Eve in a 90s/2000s suburb, walked alone. Started 2026-12-24 at 1:00, on branch `christmas`; `main` is untouched. BRIEF.md says what it is and what Caden decided, PLAN.md how the
parts fit together, README.md how to run, build and look.

## What Caden has decided (2026-12-24)
- Old incandescent colours are the point. 80% cozy, 20% uneasy. Deep blue night with a few orange lamps. Oval road, houses outside only, a park within, woods that lead back in.
- Odd things: the power cut, and something overhead that never gets clear. **The house that keeps coming back changed waits until he says so.**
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
| Sound | `src/audio/` |

## The little stories
Prints lead to the ladder and none lead away. Someone came down the couple's walk, looked at the street and went in. One line of prints comes out of the trees behind the blue house and ends at the swing
that is still moving. Another stops in the middle of the grandmother's lawn beside a paperboy's bag. A child's red bicycle stands under a tarp at the den house. The dark house has its papers piled up.
When the street goes dark, the pond still shows the lights. The snowman in the park looks at the houses.

## Speed (T550, 1680x945, walking, at a fixed 1650 MHz)
Opening view 7.6 ms median, 9.4 at the 95th percentile; by the great tree 6.9 and 8.3. Of that solids and ground 4.3, air over them with flakes, halos and smoke 1.4, haze 1.1. Camcorder about 0.5 more.
30 seconds of walking through a power cut, the flyover and both looks: no late frame out of 1,806. 580 MB on the card, 69 MB in `public/world`. Measure with `scripts/bench.mjs time` on built pages, only when nothing
else uses the card; `scripts/parts.mjs` for a quick look.

## What blind reviewers said
Four rounds, each by a new Opus and by Neon, who saw only pictures (`out/review/`, not in git). Neon's marks went from 4, 3, 5 and 6 (light, snow, period, emotion) to 6, 4, 8 and 7. The camcorder and the
colonial with the candles passed for photographs. Always praised: the street lamps, the blue night, the houses, the emptiness. Always last: snow within arm's reach.

## Weak spots
1. Nobody has listened to any of it: levels and character of every sound were judged by numbers and spectrograms.
2. Snow on evergreens and bushes from less than 2 m: better each round, still the first thing that gives it away.
3. Nativity figures are plain, pictures on indoor walls are simple shapes.
4. Edges of deep prints are jagged by a pixel at a distance: relief is marched, and that has no smoothing.
5. Televisions flicker on what is in their room only; the snow outside gets their light steadily.
6. A house's light changes a little (6 to 20%) as it goes over to its far version.

## Traps already paid for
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
