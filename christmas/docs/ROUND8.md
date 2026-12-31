# Round eight: two friends (from 2026-12-30, evening)
Caden: "build these two first, write them up, get creative with the insides and story, take time before you start designing and making them, want these to be good. Allow each agent to spawn up to 2 subagents ... use the t550 share the computer, let's cook."
**Read docs/houses/friends.md first.** It is the story of both houses and decides. After these two: `den` and `icicles`, then `show`; all three as pitched on December 30 (their ideas at the end of this file).
Restore point: `out/versions/v7-before-r8` (with `out/kit` and `out/light`). Rounds five to seven are committed and pushed (2026-12-30); builders do not touch git.

## Who does what
| Name | Files | Folder |
|---|---|---|
| santa | new `tools/kids/` (modules `ki*.py`, `build_kids.py`), `kids()` in `tools/houses/homes.py`, `tools/backs/by_kids.py`, `kids.json`; **and what both houses share: new `tools/kit/friends.py`** | `out/v8/kids` |
| watcher | new `tools/dinner/` (modules `di*.py`, `build_dinner.py`), `dinner()` in `homes.py`, `tools/backs/by_dinner.py`, `dinner.json` | `out/v8/dinner` |
| voice | `src/audio/`, `tools/audio/`, `public/audio/` | `out/v8/voice` |
| parent | the page (`src/` but for audio), `pack.py`, `plan.py`, the rest of the kit, `docs/`; the window across the park; traces of the old families in other houses | `out/v8/parent` |

**`tools/kit/friends.py`,** first thing *santa* makes, since *watcher* waits for it: the green paper with small white stars and a parcel in it (age 0 to 1), the carved chessmen with the reindeer knight, `position()` (one middle game, legal and believable, for both boards; which knight is the cork), the crayon drawing, the photograph of the two men, the pair of mugs. Pictures for both on one new sheet `friends`.

## Two stages
**One: think.** No finished object is made. Look at the shell from outside and at the rooms behind its panes as they are now; read how `party` and `candles` were done. Write `out/v8/HOUSE/HOUSE.md`: plan in numbers inside the shell that stands, what is in every room and why, the way of somebody who runs through and of somebody who stays, every deed and piece by name and box, light lamp by lamp, triangles by room, risks. Build it as grey blocks with its true lights, walk it by `reach`, look from the front door, from the best spot of each room and from the street. Take one view, the heart of the house, through `scripts/imagine.sh` and judge the answer. Better ideas than friends.md has are welcome: name them as such.
Then **stop and report** (40 lines and the paths of at most eight pictures). The parent looks at both houses side by side and says go.
**Two: build.** One room as the yardstick first, on the page; then the others; then the yard. Whole and published before polished.

## Rules of this round
1. ROUND4.md "Rules" 1 to 9, ROUND5.md "Rules" and "A new house to walk into", ROUND6.md "Rules of this round" 3 to 6, docs/DEEDS.md, ../docs/HOW-WE-WORK.md hold. Where they say "no agents of your own", this round differs:
2. **At most two helpers each,** by the native Agent tool, Opus or your own model, never more than two at a time, and none of theirs. Give a helper one room or one check with a full brief, not a share of the plan; look at what it made yourself. The usage limit is shared: a night with seven agents and helpers of their own ended after an hour and a half. No helper in stage one unless for something separate.
3. **Caden is at the machine.** Everything heavy through `~/.cache/vantage-agents/cpu` and `gpu`; single commands under about a minute; before a bake or a film look at the newest `out/lag/*.jsonl` as ROUND7.md says, and wait while he walks. Pictures and films on the T550, one browser at a time. Do not create the file `all-cores`.
4. Two layers never closer than 1.5 mm, nothing flush with a wall (`tools/layers.py`).
5. Up to 280,000 triangles a house, 0.5 ms a frame at most over what stands there today. 60 a second holds also in the watcher's hall with its hole in the roof.
6. The page knows two storeys a house: the ground and one upper floor (more than 2 m over the lot). Stairs as in `tools/candles/castairs.py`. A floor by half steps must lie clearly in one or the other.
7. Look at 1600x1000 as well as 1680x945.
8. A builder's turn does not end while its publish still runs.

## Known before we begin
- Everything about deeds across houses is in the page already (docs/DEEDS.md, "Another house"), tried by a test of the logic, not yet seen on the page.
- The two houses see each other in a line of 136 m, but snow in the air lets 7% through, and a spruce (`spruce_2`, 62 m from the watcher's) stands 1.4 m beside that line. The window in the eyepiece will be drawn as `src/world/hill.ts` draws the one on the hill, or as a picture in the glass: *parent*. *watcher* builds the telescope twice, turned up and turned down, and a clear way for the eye.
- He faces 22 degrees to the left or right of straight out of his front: work it out from `plan/plan.json`.
- Voices: ElevenLabs as in ROUND6.md "Voices"; 43,745 of 50,000 credits are used, so **at most 5,000 in this round**. Bill, Bella and Matilda go on December 31.

## The three after these (liked by Caden, 2026-12-30)
- `den`: divorced weekend father; everything he has for the child is a size behind, because he buys for the child he remembers.
- `icicles`: catalogue-perfect; the son is in no photograph because he took them all, and his room is the only real one.
- `show`: every plastic figure has a name and a labelled box but one; when one comes out again they have turned to face the house.
- Extra ones: a chair, a figure, a guest too many were in too many houses. Whether "the extra one is always you" holds is still Caden's to say.

## Came in
