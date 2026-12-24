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

## Traps already paid for
- three takes only functions in `wgslFn`: constants and structs go in a `wgsl()` node handed over as an include.
- Pictures have their top row first and v runs up: the packer turns the light coordinates over.
- Light belongs to one shape. The packer compares stamps and names whatever is out of date ("stand-ins" at its end). Changing only tints or textures keeps the light good.
- Every picture laid over the ground repeats over 256 x 224 m, and so must everything that depends on place. Flake boxes and far sheets divide both.
- Do not send a picture to the card every frame while a bake runs: the power cut stood still for half a second at a time.
- A thing and a house may not have the same name: both are files in `out/kit`.
- Never name a shell function after a program it calls.
