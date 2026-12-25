# Round three: more real (from 2026-12-24, evening; Caden: "let's cook", keep going, no stop in between)

**What Caden asked for:** better looks and realism above all; objects that look like the real thing; keep working on the interiors; a second whole house to walk into; the camcorder's own noise a bit quieter, the rest of the sound
as it goes. The camcorder's look stays. Story ideas (the years, the tapes) wait.

**Versions:** tag `christmas-v1` is round one, `christmas-v2` is the state before this round. What git does not hold of v2 (built shapes, light, films) lies in `out/versions/v2`. Do not touch either.

## What gives it away (looked at on December 24, `out/v3/before/`)
| What | Seen in | Why |
|---|---|---|
| Nothing indoors shines: wood, tile, fridge, lamp feet, picture glass are all matt card | every room | `solids.ts` mirrors only the light of the outdoor air, 2.5 m off; rooms and lamps are not in it |
| Blotches and hard-edged patches of light on walls and ceilings | kitchen ceiling, hall, bath, baby's room | one light picture of 2048 for a whole house, 30 to 50 texels a metre |
| Wood grain far too large and dark; it reads as drawn | doors, cupboards, coffee table, picture frames | scale and contrast of `oak` and `walnut` |
| Wallpaper pattern too large, the same in most rooms | living room, kitchen, bedroom | one texture, one scale |
| Pictures and photographs are flat shapes without faces | living room, hall, calendar | drawn as polygons |
| Cloth is stiff and faceted: curtains, quilts, bedding, coats, sofa | everywhere | modelled by formula, never draped |
| Walls beside lamps turn lemon yellow on tape | living room, front door | the tape's colour, not the room's: by eye it is amber |
| Cars: paint like clay, dark lines for gaps, soft fronts | sedans most | no street in the paint, too few triangles at the nose |
| Snow on bushes sits in white balls | every front | known weak spot 2 |
| Lawns are smooth over large stretches | everywhere | known weak spot 4 |

## Order of work
**1. One room as the yardstick (Claude, alone).** The living room of `ladder`, taken as far as it goes: reflections of the room and glints of its lamps, finer light without blotches, right grain and pattern, draped cloth, real
pictures, walls that stay amber on tape. Everything after this is measured against it, and whatever it needs in the shader, the bake and the palette is settled before anyone else starts. Shown to Caden as pairs, before and after.

**2. Side by side (Opus agents, each with files of its own).**
| Who | What | Files |
|---|---|---|
| Rooms | The other rooms of `ladder` up to the yardstick | `tools/home/` |
| Things | Furniture and small things all houses share: seen through thirteen windows | `tools/rooms/` |
| Cars and street | Cars first, then payphone, mailboxes, bench, bins, bicycle | `tools/props/cars.py`, `car_*.py`, `street.py`, `kerb.py` |
| Snow and yards | Snow on bushes, lawns with drifts and hollows, snowmen, plastic figures | `tools/houses/green.py`, `tools/props/` else, lawns through the parent |
| Sound | Camcorder quieter while it only runs; then the second house | `src/audio/`, `tools/audio/` |
| Parent | Shader, bake, palette, plan, pack, reviews, git | `src/` else, `tools/kit/`, `tools/light/`, `tools/plan.py`, `docs/` |

**3. The second house: `grandmother`.** Cape, 9.8 by 7.3 m, white with green shutters. It differs from `ladder` in all things: older, fuller, tidier, crocheted covers, a hundred framed grandchildren, a ceramic tree, a chair that
faces the street beside the telephone. Plan and walls first by one agent, then its rooms by two or three: living room, dining room, kitchen, her bedroom, sewing room, bath, hall with a staircase. The ground floor first. The two
rooms under the roof that she keeps ready come after it: `floors.ts` always takes the highest floor at a spot, so two storeys need work on where one stands and what stops one.

**4. All together.** Full relight, speed, fresh eyes, the smoke walk, then the same takes filmed again beside v2.

## Checks
- **Pairs, not marks:** the same view in v2 and v3, shuffled, for a new Opus agent and for Neon. Both through the tape and by eye. A thing that loses its pair goes back.
- **Speed:** on the T550 at 1680x945 through the tape, no worse than 8 ms in the middle and 11 at the 95th percentile (now 3.7 and 5.5).
- **Sol** (Codex, `high`) reviews the code of shader, bake and floors. **Neon** is the second opinion on pictures and on speed.
- Weight: `public/world` is 88 MB and every version stays in git for good. Committed once at the end; above 130 MB ask Caden.

## Rules
Those of ROUND2.md ("Rules for all") and BRIEF.md hold. New: nothing may be judged finished by eye alone, look at it zoomed in through the tape as well; and do not lose the warmth, v2 is liked.

## What builders have that is new
- **Light** is kept against each neighbourhood's own brightest spot (`measured` in pack.py), so dim corners no longer come out in patches; walk-in insides have pictures of 4096. Contact shade is real now: things must touch what they stand on.
- **Reflections indoors** (`src/world/mirrors.ts`): every room of a walk-in house is looked at once from its middle, and everything in it throws that back, sharp or blurred by its material's roughness. So the choice of material tells at
  once: `glaze` for ceramic, `enamel` for appliances and tubs, `chrome` (tint it for brass), `metal`, `plastic` for vinyl and bakelite, `oak`/`walnut` are varnished, `paint` is semi-gloss, `trim` satin, `cloth_plain`/`wool`/`carpet` dull.
  Cars and what stands outside will get the same from the parent. Round every edge a hand would find round (`bevel_box`, `puff`, `lathe`): a rounded edge catches a line of light, a sharp one looks like card.
- **Cloth** (`tools/kit/drape.py`): `throw` lets a sheet fall on whatever was built before it, `curtain` hangs a gathered panel; results are kept in `out/cloth`. Use it for whatever is woven and hangs or lies. Mind the triangles: a cell of 3 to 6 cm.
- **Materials** at the end of palette.py: `glaze`, `enamel`, `tile`, `wallpaper_small`, `lace` (cut out, a leaf like sprigs), `prints` and `snaps` (whole pictures, sixteen to a sheet, `tools/kit/prints.py`). `oak`, `walnut`, `wallpaper` are calmer
  and finer than they were: do not scale their `tile` up again. Nobody but the parent edits palette.py or textures.py; ask in the report.
- Self-lit things are never one flat colour: a shade is hot where the bulb stands behind it and falls off to its rims, a plastic figure has a bright belly and dim hands.
- **What to look for first**, in this order: outline, edges, contact with the ground, material, small irregularities, wear, dirt. Look through the tape too (`QUERY="look=wide"`), and zoomed in (`&zoom=0.6`).

## Where it stands (2026-12-24, 21:05)
Done by the parent, not committed, not fully relit: measured light, insides at 4096, reflections (rooms, cars, panes from within), calmer woods and papers, cloth, the living room, walls that stay amber on tape, televisions that no longer
burn out, frost that differs from pane to pane, the drum of the camcorder 13 dB down, drifts and low humps in the lawns (`plan.py`; ground, air and things still carry the light of the old lawns).
Under way, each with a LOG.md: pictures (`out/v3/prints`), cars and street (`out/v3/cars`), snow and yards (`out/v3/snow`), grandmother's plan and walls (`out/v3/gran`), kitchen (`out/home/kitchen3`), bedrooms, bath, hall (`out/home/beds3`),
shared furniture (`out/v3/rooms`). Then: furnish grandmother's house, `FINAL=1 AIR=1 tools/bake.sh`, Sol on the shader and the bake, pairs for fresh eyes, speed on a quiet card, films again.

**Caden, 21:20: family photographs are made with image generation, and the faces in them are blurred.** Invented people only. This overrides the brief's "generated pictures are reference only" for photographs in frames, nothing else.
