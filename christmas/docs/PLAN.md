# Plan: how the neighborhood is built

Read BRIEF.md first. This is the technical plan and the contract between its parts. Change a contract only here, and tell whoever builds on it.

## The idea in one paragraph
Nothing but snow, twinkling bulbs, televisions and the walker moves, so light is worked out beforehand and the page only mixes it. Everything electric in one spot goes
off and on together, so the page needs **three lights stored apart: electric (in colour), sodium (one number) and night sky (one number)**, and a small picture of how
strongly the mains is up at each place. One coarse 3D picture of the light in the air is shared by haze, flakes, trees and breath.

## World
- Metres, three.js axes: x right, y up, z toward the viewer at yaw 0. Walker looks along (-sin yaw, -cos yaw), as on the bridge.
- **The world is a tile, W = 320 by D = 288 m (256 by 224 until round four; W and D of `layout.ts`, `tile` of plan.json), that repeats without end** (a torus). The neighborhood sits in its middle, woods fill the rest, so walking out through the
  woods on one side leads back in from the other: 100 to 120 m of trees, thick enough in the middle that neither side is seen. The walker's position is wrapped into the tile. Each thing is drawn once, at whichever of its
  copies is nearest the eye; things fade out before half a tile (about 110 m), where haze has already taken all but the bulbs. Every picture laid over the ground
  covers exactly the tile and repeats, so no shader needs to know about it.
- Road: closed oval, centre line about 58 by 36 m half-axes (a little squarer than an ellipse, very slightly bent), 8 m wide. Thirteen or so lots outside it. The park inside.
- Ground height: road level, yards rise 0.4 to 1 m to the houses, the park has a sledding hill of about 3.5 m (which hides the far side) and a pond in a hollow.

## Files: who makes what, from what
| Step | Makes | Needs |
|---|---|---|
| `tools/plan.py` (numpy only, seconds) | `plan/plan.json`: road, lots, placements of every asset, trees, lamps, woods; `plan/ground.npy` heights | nothing |
| `tools/houses/`, `tools/home/`, `tools/rooms/`, `tools/props/`, `tools/trees/` (Blender) | `out/kit/NAME.blend` and `NAME.json`, one asset each | `tools/kit/` |
| `tools/light/` (warp, rays on the T550) | `out/light/`: a light picture for each house, light on the corners of props, the ground's light, the air's | plan and kit |
| `tools/pack.py` | `public/world/`: everything the page loads | the above |
| `src/` | the page | `public/world/` |

## Asset contract (Blender side)
- Built by script, no hand work, repeatable: `tools/blender-gpu.sh -b --factory-startup -P tools/houses/build.py -- NAME`.
- `out/kit/NAME.blend` holds one collection called NAME, in Blender axes (z up). Origin on the ground under the middle of the front; **the front faces -y**.
  The page has x = X, y = Z, z = -Y, so a front faces +z at yaw 0.
- Meshes in it, each a single joined object with transforms applied:
  - `NAME.near`: as seen from 0 to 14 m. `NAME.far`: from 14 m on, about a fifth of the triangles, same outline, same two UV maps.
  - `NAME.pane` (houses, cars, whatever has windows): glass, for frost and a faint reflection, drawn over the rest.
- Corner data on every mesh: UV map `tile` in metres along the material (for textures that repeat); UV map `light` unique, 0 to 1, no overlaps, 4 texels of gutter at the asset's
  picture size (houses only: 2048, rooms included); color attribute `tint` (byte, corner domain), rgb multiplies the material's colour (0.5 is unchanged), alpha is dirt and wear.
- Material slots are only names from `tools/kit/palette.py`. Snow lying on things is modelled, as its own closed shell with the material `snow`, thick (10 to 18 cm on roofs,
  rounded lips over the eaves), never a white top colour.
- `tools/kit/kit.py` is the contract in code: `Asset`, `Mesh` (boxes, tubes, lathes, sheets, snow, frames), `save()`. `tools/kit/clay.py` sculpts with distance fields (page axes there: y up, z forward).
  `tools/props/build.py` shows a whole asset. `tools/kit/night.py` looks at one at night by its own bulbs, or `--day`. Look after every change; judge against `out/concepts/`.
- Light units: a 60 W table lamp is 1.0. Never give a material its own glow except `lit` (tint is its colour, tint alpha times 8 its strength), `screen`, and `curtain`, which lets light through.
- Triangles: house near 40k with its rooms, far 8k; car 12k and 2k; snowman and plastic figures 6k and 800; small things 500 to 2k.
- `out/kit/NAME.json`, in the asset's own Blender axes:
  `bulbs`: [{kind: "c9"|"c7"|"mini"|"icicle"|"candle"|"bubble", color: "red"|"green"|"blue"|"amber"|"yellow"|"white"|"pink", at: [x,y,z], dir: [x,y,z], string: 3, dead: false, blink: 0|1|2, buried: 0..1}]
  (dir: from socket to tip; blink 1 is on its own, 2 is the whole string; buried: how much snow lies over it),
  `lamps`: [{kind: "porch"|"table"|"ceiling"|"candle"|"fire"|"tv"|"figure"|"sodium", at, color: [r,g,b] linear, much (against a 60 W lamp), size, room}],
  `solids`: footprints nobody walks through: [{poly: [[x,y],...]} or {at: [x,y], r}], with `top` where one can step over,
  `sounds`: [{kind: "tv"|"music"|"furnace"|"hum"|"clock"|"creak", at}], `rooms`: [{name, window: [centre, width, height, sill]}].

## Light
- Bulbs are the light sources, at their real places, colours and sizes. Units: a table lamp of 60 W is 1.0 in total; everything else against that, incandescent efficiency included.
- For houses: two pictures without alpha (the packer keeps none): `NAME_a` 2048, electric RGB; `NAME_b` 1024, red sky, green sodium, blue television. Each stored as `sqrt(x / most)`, with its own
  `most` for each channel in the asset's JSON, 99.95th percentile of its texels, never clipped harder. Mipmaps are averaged as light, not as roots. They travel as AVIF and are packed to BC7 on arrival.
- For props and bushes: the same five numbers on each corner, for each placement, since the light differs from place to place.
- Snow over buried bulbs: glow worked out per corner from the bulbs inside (falls off with the snow between), added to `electric`.
- Ground: the same numbers over the tile at 1/8 m (2560 x 2304), finer patches later if it needs them, and the direction the light mostly comes from at 1/4 m, so prints and drifts have lit and shaded sides.
- Air: 320 x 288 x 32 cells of 1 x 1 x 0.6 m from y = -1.2 up, `rgba16float`: electric light through each point from all round in rgb, sodium in alpha, houses and hills casting shade. Cells inside
  walls take their light from the nearest cell outside, so nothing leaks a dark or bright edge. With it a `cover` map (1/4 m): height of the lowest roof over each spot, so no snow falls or drifts indoors.
- Ground and air are worked out by shooting shadow rays at the bulbs themselves on the GPU, not by Cycles. Houses, rooms and props are done the same way; Cycles was only the yardstick.
- **Which circuit lights a spot** is baked with the ground: for every cell of 1 m the two circuits (house, park, lamp) that give it most, and how much of the light is theirs. When something goes
  off or on, the page works out from that a 320 x 288 picture, `mains`: r how far the electric light there is up, g the sodium. Air, ground, trees and props read it by place; a house reads its own circuit.
- What twinkles does so by itself: its light on other things stays steady. Televisions flicker on what is in their room (a channel of their own) and in a faint patch on the snow outside.
- Night sky: blue, from above, a touch brighter toward the town's glow in one direction; constant.

## Page
Copied from the bridge and then its own: `core/` (walker, gait, gaze, glow, shader, random, squeeze, moves, testing), `snow.ts`, `flurry.ts`, `haze.ts`, `footprints.ts`, `deck.ts` as the ground, `lens.ts`,
`optics.ts`, `breath.ts`, all of `audio/`, and the scripts. Passes, in order: solids and ground (4 samples, distance in alpha as `exp(-0.02 d)`), air at half size, then into one picture: solids through air,
bulbs, flakes; glow; the lens.
- One material draws every baked thing: texture arrays indexed by palette layer, light from the asset's picture or its corners. A second draws ground, a third trees, a fourth bulbs, a fifth panes.
- Bulbs are drawn with the solids, opaque, with their own depth and distance, so a branch or a sash hides them cleanly and the haze takes the right share. Up close a shape with a filament in
  coloured glass; from a few metres on a round spark never smaller than a pixel or so, dimmed by as much as it was enlarged, so strings neither flicker nor fade.
- Flakes repeat in boxes of 32, 16 and 6.4 m and far sheets hang 8 m apart: whole numbers in 320 and 288, so wrapping the walker never shows.
- Walking: anywhere but through `solids`; height from the ground picture. Snow is 15 cm in yards (deep prints), packed on the road (shallow), bare black ice on the swept part of the pond.
- V: eyes or camcorder, Shift+V its bars, the wheel its zoom. Number keys: odd things. M: music. No other keys.
- The camcorder is the usual way in. For it the scene is drawn 552 lines tall. `view.tele` says how many times larger things look than to the eye; every distance at which something is simplified or left out goes by it.
- Floors (`floors` in an asset's JSON) carry the walker indoors; the ground runs on under every house, so a room below the snow needs a hole (`SUNKEN` in plan.py). Floors may lie over one another (`Asset.upper` while building): `floors.ts` and `obstacles.ts` go by how high the feet are.
- Circuits: 1 to 13 the houses, 14 the park, 15 to 19 the street lamps, 20 the little tree in the woods, which hangs on nothing and stays on.
- Things the page moves or swaps are assets of their own (`MOVING` in pack.py) and get their light from the air, or, indoors, from what the packer reads off the room's own light picture under them (`light_at`): toy train, swings, record, and what is left out for him (`eve` in an asset's JSON). `steam` lists where something steams.

## Budget at 1680x945 on the T550, milliseconds
Solids, ground, trees 4.0; air 0.8; air over solids, bulbs, flakes 1.8; glow 0.4; lens 0.4; slack 0.6. Total 8.0. Under 900 MB on the card. (Meant to be under 60 MB to download; it has grown to about 125.) What it really costs is in HANDOFF.md.

## Who owned which files in round one (round two: ROUND2.md)
Nobody writes outside their own. The parent agent commits; helpers do not touch git.
| Owner | Files |
|---|---|
| Parent | `docs/`, `tools/plan.py`, `tools/kit/`, `tools/pack.py`, `src/` except below |
| Houses | `tools/houses/` |
| Rooms | `tools/rooms/` |
| Props | `tools/props/` |
| Trees | `tools/trees/` |
| Light | `tools/light/` |
| Sound | `src/audio/`, `tools/audio/`, `public/audio/`, `scripts/listen.mjs` |
| Seeing | `src/world/lens.ts`, `src/world/optics.ts`, `src/world/camcorder.ts` |

## Order of work
1. Skeleton: plan, ground, sky, air, flakes, walking, prints, placeholder boxes with real bulbs. Walkable and timed before any art lands.
2. One house taken all the way, with one room, lit and packed. Judge against concept 2, 3 and 4. Fix the contract.
3. The rest of the houses, rooms, props, trees in parallel. Sound and camcorder in parallel from the start.
4. Full light, power cut, Santa, tiny details. Then rounds of looking, naming the worst thing, fixing it.
