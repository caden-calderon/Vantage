# Where the neighborhood stands

Christmas Eve in a 90s/2000s suburb, walked alone. Started 2026-12-24 at 1:00, on branch `christmas`; `main` holds round two (tags `christmas-v1`, `-v2`, `-v4`; the third round went into the fourth). ROUND2.md says what came of his first walk, ROUND3.md what round three made more real, ROUND4.md what he marked on his second walk and what became of it, GRAN.md how the grandmother's house is laid out, STORIES.md who lives in which house. BRIEF.md says what it is and what Caden decided, PLAN.md how the
parts fit together, README.md how to run, build and look.

**Round five (2026-12-27, docs/ROUND5.md):** eight houses can be walked into (`ladder`, `grandmother`, `blue`, `couple`, `dark`, `engineer`, `candles`, `party`), every one with a back yard and a way out to it; walks are cleared; the camcorder has a lamp. How each house was thought: docs/houses/, out/v5/HOUSE/*.md. Not committed until he says so.

**Round eight (from 2026-12-30, docs/ROUND8.md):** the last five houses. First `kids` (Santa) and `dinner` (the watcher), one story in two houses: docs/houses/friends.md. Then `den` and `icicles`, then `show`.

## What Caden has decided (2026-12-24)
- Old incandescent colours are the point. 80% cozy, 20% uneasy. Deep blue night with a few orange lamps. Oval road, houses outside only, a park within, woods that lead back in.
- Odd things: the power cut, and something overhead that never gets clear. **The house that keeps coming back changed waits until he says so.**
- The camcorder is how one sees, by default; whether full screen or between bars is still open. It should keep getting more real.
- Every house has a silent story. By the end all thirteen shall be walked into, none of them rushed (2026-12-27). For now no further ones: the eight there are come first.
- **Nobody is made to wait:** what changes answers to where one goes, never to a clock (docs/DEEDS.md).
- A steady 60 frames a second comes before everything; a bigger download is fine.
- Family photographs in frames are made with image generation: invented people, their faces blurred. Everything else stays free (CC0) or our own.
- The night before December 25 he gave a free hand: Santa's "ho, ho, ho", the power going by itself once or twice, a little tree in the woods. About 10 ms a frame on his T550 is fine as long as 60 a second holds.
- Everything reviewed by fresh eyes; Claude leads on design and speed, Neon gives second opinions.

## Map of the page
| Part | Where |
|---|---|
| Order of passes | `src/world/index.ts` |
| Files from the pack; three light numbers apart: electric rgb, sodium, sky | `data.ts`, `crate.ts` |
| Light in the air (one 3D picture), the night sky | `light.ts` |
| Mains: who is up, in what colour; the cut and the return; the cut that comes by itself | `power.ts`, `outage.ts` |
| Ground, ice, prints and tyres, whose tracks they are | `ground.ts`, `prints.ts`, `boots.ts`, `tracks.ts` |
| Houses, yards, window glass; trees; what moves or is changed behind one's back; bulbs and their streaks in the ice; smoke; what burns | `solids.ts`, `trees.ts`, `moving.ts`, `bulbs.ts`, `smoke.ts`, `flames.ts` |
| What rooms and cars throw back: each looked at once from its middle | `mirrors.ts` |
| Haze, far snow, flakes | `haze.ts`, `weather.ts`, `snow.ts`, `flurry.ts` |
| What passes over | `omen.ts` |
| Eyes; the camcorder; exposure, breath | `lens.ts`, `camcorder.ts`, `optics.ts`, `breath.ts` |
| Where a body cannot go, by the height of its feet; where a face has no room; stairs as a slope | `obstacles.ts`, `headroom.ts`, `src/core/footing.ts` |
| What answers to a visitor: doors that swing, things that come and go, a flash | `deeds.ts` (docs/DEEDS.md) |
| The signalman's train; what hangs and turns; painted flowers that glow; light out of an opened door | `rail.ts`, `moving.ts` |
| The camcorder's lamp, and what only it finds: reflectors, a doe's eyes | `torchAt` in `light.ts`, `solids.ts`, `eyes.ts` |
| The second line of prints in the woods | `company.ts` |
| Floors indoors; the zoom; the date on the tape | `floors.ts`, `zoom.ts`, `stamp.ts` |
| Films and photographs | `src/core/film.ts`, `src/audio/film.ts`, `scripts/film.mjs`, `scripts/cut.mjs`, `film/` |
| Sound | `src/audio/`; who hears what in which house: `stories.ts` |

## The little stories
Prints lead to the ladder and none lead away. Someone came down the couple's walk, looked at the street and went in. One line of prints comes out of the trees behind the blue house and ends at the swing
that is still moving. Another stops in the middle of the grandmother's lawn beside a paperboy's bag. A child's red bicycle stands under a tarp at the den house. The dark house has its papers piled up.
The snowman in the park looks at the houses. Once Santa has passed over, the cookies in the open house are eaten and three parcels lie by the little tree in the woods; in the middle of the woods somebody smaller may have walked beside one for a while.

## Speed (T550, 1680x945, walking, through the camcorder)
(Round four; for round five see ROUND5.md.) 4 to 6 ms on the street and in the park, 5 to 6 in the three houses, 6.8 to 8.4 in the middle of the woods; at the 95th percentile 10.8 at worst. A frame at 60 a second has 16.7. A minute of a visitor's walk with every key, power cut and flyover
among it: 3,572 frames, 99 of 100 within 16.8 ms, the longest 50 (`scripts/smoke.mjs`). About 128 MB in `public/world`; Caden wants to be asked above 130. The list of places: `scripts/shoot.mjs` with `NAME=time@VIEW`.

## What blind reviewers said
Eight rounds by new Opus agents and by Neon, who saw only pictures (`out/review/`, not in git). Marks out of 10 hardly move from round to round (last: light 4.5 to 6, snow 3.5 to 4, period 7.5 to 8, emotion 7), so ask for pairs instead:
the same views before and after, shuffled (`out/review/ask_ab.txt`). On December 24 the evening's version beat the morning's as a photograph in ten pairs of ten for Opus and nine of ten for Neon.
Always praised: the street lamps, the blue night, rooms behind glass, the emptiness. Always last: snow on plants from less than 3 m.

Round two, ninth review (evening of December 24): against round one, Opus took the new version in ten pairs of ten, Neon in six; Neon's four went to milky car windows, a railway signal beside a car, a television without picture and streamers.
All but the streamers were changed after that. Through the tape both found lamplit snow too brown, flakes too hard and bulbs too white; that was changed as well and nobody new has looked since.

## Weak spots
1. Nobody has listened to any of it: levels and character of every sound were judged by numbers and spectrograms.
2. Snow on boughs within 1 m is smooth where it should be loose.
3. The buried car meets the snow in a hard edge and reads as a grey dome from far off.
4. Snow angels look a little stamped.
5. Televisions flicker on what is in their room only.
6. The nativity's faces are simple from 1.5 m.

## What could come next
First of all what Caden marks after his walk. Then the weak spots above; the recurring house, once he says the scene itself is good.

## Traps already paid for
- The ground has light of its own: after new lamps out of doors run `tools/light/air.py`, then `things.py --all`, or snow that was built shines out of snow that was not.
- A front doorway laid with snow is no floor to `src/audio/floors.ts` unless it is thin and in the doorway itself; without it a house is silent. The console says so.
- `public/world/tex` must hold as many pictures as the palette has materials: new ones go at its END, and `pack.py` puts in a stand-in for what is not made yet.
- A command an agent leaves running in the background dies with its turn.
- `solids.ts` draws fronts only, `trees.ts` both sides: a leaf or twig that is one triangle needs winding toward where people stand, or a second face. A roof wound the wrong way is black.
- Dark paint in the dark is a hole: doors at the back of a house need pale paint, not more light.
- What the bake has not met cannot catch light: things of their own indoors get it from `light_at` in pack.py.
- Two programs filling the card at once (Blender and Warp) end in CUDA error 700: both take the same lock, `tools/blender-gpu.sh` included.
- Fires and candles lie in the light pictures where street lamps have theirs (`flames` in out/light/NAME.json): a room keeps its fire when the power goes.
- `tools/kit/clash.py` and `tools/stands.py` find what stands in what, `scripts/body.mjs` where a body sticks. Run them after moving furniture.
- Light kept in 8 bits against one brightest spot for a whole house comes out in blotches: `measured()` in pack.py keeps it against each neighbourhood's own.
- Faint lamps drawn by lot leave grain that no blur takes away; `FINAL=1` asks every lamp.
- A house one can walk into must be filled in the map of what snow cannot reach (`indoors()` in light/world.py), or it snows on the stairs.
- Look up what a number on a door or a shirt means before it goes in.
- A film shot while a bake runs can find the card full (4 GB): rooms come out black. Wait for the card.
- When a filmed walk stands still, `DRAFT=12 scripts/film.mjs` prints where it was second by second; a body needs 0.3 m on each side of a jamb.
- The ground is one sheet and runs through houses. A room lower than the snow outside needs a hole (`SUNKEN` in plan.py): deep, so that its edge falls inside the wall, and starting well behind the wall's face.
- Something laid on the road at the snow's own height comes out blotched: the snow's unevenness stands through it. Lift it 3 to 4 cm.
- New things go into plan.py after what is there, with a random generator of their own, or every tree moves.
- The camcorder's white balance turns a lamp's yellow out of the picture and blue snow teal. What is dim may not lean to green (`record` in camcorder.ts), and gain takes colour away.
- three takes only functions in `wgslFn`: constants and structs go in a `wgsl()` node handed over as an include.
- Pictures have their top row first and v runs up: the packer turns the light coordinates over.
- Light belongs to one shape. The packer compares stamps and names whatever is out of date ("stand-ins" at its end). Changing only tints or textures keeps the light good.
- Every picture laid over the ground repeats over 320 x 288 m (`layout.ts`), and so must everything that depends on place. Flake boxes and far sheets divide both.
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
